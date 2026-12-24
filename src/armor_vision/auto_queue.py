"""Automated training queue with TensorBoard convergence detection and epoch auto-extension.

Workflow:
1. Optionally watch an already-running `armor-train` process until it exits.
2. Inspect TensorBoard validation curves (`val/loss`, `val/score`, `val/corner_mean_orig_px`).
   - If the run is still actively improving and below `max_total_epochs`, automatically resume
     from `last.ckpt` with `+extend_epochs` into the same run directory and re-check.
   - Once converged (or capped / overfitting detected), optionally export FP32+INT8 OpenVINO IR
     and run side-by-side validation evaluation against legacy baselines.
3. Proceed sequentially through the configured list of experiments, applying the same
   train -> check-convergence -> extend -> export -> eval loop to each experiment.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

log = logging.getLogger("armor_vision.auto_queue")

DEFAULT_EXPERIMENTS: tuple[str, ...] = (
    "phase2_hgnetv2_b0_p3p4",
    "phase2_hgnetv2_b1_acc",
    "phase2_mnv4_small_p2",
    "phase2_hgnetv2_b0_p2",
)

_CKPT_SCORE_RE = re.compile(r"f1_([0-9]+(?:\.[0-9]+)?)-err_([0-9]+(?:\.[0-9]+)?)")


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    """Single validation epoch snapshot extracted from TensorBoard event logs."""

    step: int
    val_loss: float
    val_score: float
    val_f1_70: float
    corner_mean: float
    corner_p95: float


@dataclass(frozen=True, slots=True)
class ConvergenceConfig:
    """Thresholds controlling automatic epoch extension vs convergence declaration."""

    window: int = 15
    tail_avg: int = 5
    min_epochs_for_check: int = 30
    max_total_epochs: int = 240
    extend_epochs: int = 40
    min_loss_drop: float = 0.025
    min_score_gain: float = 0.002
    min_corner_drop: float = 0.025
    overfit_loss_tol: float = 0.03


@dataclass(frozen=True, slots=True)
class ConvergenceDecision:
    """Structured decision indicating whether a run has converged or should extend epochs."""

    converged: bool
    should_extend: bool
    current_epochs: int
    next_max_epochs: int | None
    reason: str
    num_logged_epochs: int
    best_score: float
    best_corner_mean: float
    latest_val_loss: float
    min_val_loss: float


def load_run_metrics(run_dir: Path) -> list[EpochMetrics]:
    """Load and merge chronological validation metrics across all TensorBoard event files."""
    tb_root = run_dir / "tensorboard"
    if not tb_root.is_dir():
        return []

    event_files = sorted(
        tb_root.rglob("events.out.tfevents.*"),
        key=lambda p: (p.stat().st_mtime, str(p)),
    )
    if not event_files:
        return []

    per_step: dict[int, dict[str, float]] = {}
    wanted = (
        "val/loss",
        "val/score",
        "val/f1_70",
        "val/corner_mean_orig_px",
        "val/corner_p95_orig_px",
    )

    for ev_file in event_files:
        ea = EventAccumulator(str(ev_file), size_guidance={"scalars": 0})
        ea.Reload()
        available = set(ea.Tags().get("scalars", []))
        for tag in wanted:
            if tag not in available:
                continue
            for ev in ea.Scalars(tag):
                slot = per_step.setdefault(int(ev.step), {})
                slot[tag] = float(ev.value)

    rows: list[EpochMetrics] = []
    for step in sorted(per_step):
        rec = per_step[step]
        if "val/loss" not in rec or "val/score" not in rec:
            continue
        rows.append(
            EpochMetrics(
                step=step,
                val_loss=rec["val/loss"],
                val_score=rec["val/score"],
                val_f1_70=rec.get("val/f1_70", 0.0),
                corner_mean=rec.get("val/corner_mean_orig_px", 999.0),
                corner_p95=rec.get("val/corner_p95_orig_px", 999.0),
            )
        )
    return rows


def read_completed_epochs(run_dir: Path, fallback_count: int = 0) -> int:
    """Read completed epoch count (`epoch + 1`) from `checkpoints/last.ckpt` if available."""
    last_ckpt = run_dir / "checkpoints" / "last.ckpt"
    if last_ckpt.is_file():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if "epoch" in ckpt:
            return int(ckpt["epoch"]) + 1
    return int(fallback_count)


def select_best_checkpoint(run_dir: Path) -> Path | None:
    """Return the highest `val/score` checkpoint in `run_dir/checkpoints`, fallback `last.ckpt`."""
    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        return None

    candidates = [p for p in sorted(ckpt_dir.glob("*.ckpt")) if p.name != "last.ckpt"]
    best_path: Path | None = None
    best_composite = float("-inf")
    for path in candidates:
        m = _CKPT_SCORE_RE.search(path.name)
        if m:
            f1 = float(m.group(1))
            err = float(m.group(2))
            composite = f1 - 0.01 * min(err, 20.0) if f1 > 0.0 else 0.0
            if composite > best_composite:
                best_composite = composite
                best_path = path

    if best_path is not None:
        return best_path
    if candidates:
        return max(candidates, key=lambda p: p.stat().st_mtime)
    last_ckpt = ckpt_dir / "last.ckpt"
    return last_ckpt if last_ckpt.is_file() else None


def assess_convergence(
    metrics: Sequence[EpochMetrics],
    current_epochs: int,
    cfg: ConvergenceConfig,
) -> ConvergenceDecision:
    """Decide whether training has converged or should extend epochs."""
    n = len(metrics)
    if n == 0:
        return ConvergenceDecision(
            converged=True,
            should_extend=False,
            current_epochs=current_epochs,
            next_max_epochs=None,
            reason="No TensorBoard validation metrics found; skipping auto-extension.",
            num_logged_epochs=0,
            best_score=0.0,
            best_corner_mean=999.0,
            latest_val_loss=float("nan"),
            min_val_loss=float("nan"),
        )

    best_score = max(m.val_score for m in metrics)
    best_corner = min(m.corner_mean for m in metrics)
    min_val_loss = min(m.val_loss for m in metrics)
    latest_val_loss = metrics[-1].val_loss

    if current_epochs >= cfg.max_total_epochs:
        return ConvergenceDecision(
            converged=True,
            should_extend=False,
            current_epochs=current_epochs,
            next_max_epochs=None,
            reason=f"Reached max_total_epochs cap ({current_epochs}/{cfg.max_total_epochs}).",
            num_logged_epochs=n,
            best_score=best_score,
            best_corner_mean=best_corner,
            latest_val_loss=latest_val_loss,
            min_val_loss=min_val_loss,
        )

    min_needed = max(cfg.window + 2, cfg.tail_avg * 2)
    if n < min_needed:
        return ConvergenceDecision(
            converged=True,
            should_extend=False,
            current_epochs=current_epochs,
            next_max_epochs=None,
            reason=f"Only {n} logged validation epochs (< {min_needed}); cannot reliably extend.",
            num_logged_epochs=n,
            best_score=best_score,
            best_corner_mean=best_corner,
            latest_val_loss=latest_val_loss,
            min_val_loss=min_val_loss,
        )

    tail = metrics[-cfg.tail_avg :]
    tail_loss = sum(m.val_loss for m in tail) / float(len(tail))
    best_loss_idx = min(range(n), key=lambda idx: metrics[idx].val_loss)

    # Overfitting / divergence guard: only trigger when min val/loss occurred BEFORE the tail
    # and recent tail mean has drifted above that earlier minimum (never on a falling loss curve).
    if best_loss_idx < n - cfg.tail_avg and tail_loss > min_val_loss + cfg.overfit_loss_tol:
        return ConvergenceDecision(
            converged=True,
            should_extend=False,
            current_epochs=current_epochs,
            next_max_epochs=None,
            reason=(
                f"val/loss plateaued or rising (tail{cfg.tail_avg}={tail_loss:.4f} > "
                f"earlier min={min_val_loss:.4f} + {cfg.overfit_loss_tol:.3f}); declaring converged."
            ),
            num_logged_epochs=n,
            best_score=best_score,
            best_corner_mean=best_corner,
            latest_val_loss=latest_val_loss,
            min_val_loss=min_val_loss,
        )

    prior = metrics[: -cfg.window]
    recent = metrics[-cfg.window :]
    early_recent = recent[: max(1, cfg.window // 2)]
    early_recent_loss = sum(m.val_loss for m in early_recent) / float(len(early_recent))

    loss_drop = early_recent_loss - tail_loss
    prior_best_score = max(m.val_score for m in prior)
    recent_best_score = max(m.val_score for m in recent)
    score_gain = recent_best_score - prior_best_score

    prior_best_corner = min(m.corner_mean for m in prior)
    recent_best_corner = min(m.corner_mean for m in recent)
    corner_drop = prior_best_corner - recent_best_corner

    reasons: list[str] = []
    if loss_drop >= cfg.min_loss_drop:
        reasons.append(f"val/loss dropped {loss_drop:.4f} (>= {cfg.min_loss_drop})")
    if score_gain >= cfg.min_score_gain:
        reasons.append(f"val/score gained +{score_gain:.4f} (>= {cfg.min_score_gain})")
    if corner_drop >= cfg.min_corner_drop:
        reasons.append(f"corner_mean improved -{corner_drop:.3f}px (>= {cfg.min_corner_drop}px)")

    if reasons and current_epochs >= cfg.min_epochs_for_check:
        next_max = min(cfg.max_total_epochs, current_epochs + cfg.extend_epochs)
        return ConvergenceDecision(
            converged=False,
            should_extend=True,
            current_epochs=current_epochs,
            next_max_epochs=next_max,
            reason=f"Still improving in last {cfg.window} epochs ({'; '.join(reasons)}); "
            f"extending {current_epochs} -> {next_max} epochs.",
            num_logged_epochs=n,
            best_score=best_score,
            best_corner_mean=best_corner,
            latest_val_loss=latest_val_loss,
            min_val_loss=min_val_loss,
        )

    if current_epochs < cfg.min_epochs_for_check:
        next_max = min(cfg.max_total_epochs, current_epochs + cfg.extend_epochs)
        return ConvergenceDecision(
            converged=False,
            should_extend=True,
            current_epochs=current_epochs,
            next_max_epochs=next_max,
            reason=f"Only {current_epochs} epochs completed (< min_epochs_for_check="
            f"{cfg.min_epochs_for_check}); extending to {next_max}.",
            num_logged_epochs=n,
            best_score=best_score,
            best_corner_mean=best_corner,
            latest_val_loss=latest_val_loss,
            min_val_loss=min_val_loss,
        )

    return ConvergenceDecision(
        converged=True,
        should_extend=False,
        current_epochs=current_epochs,
        next_max_epochs=None,
        reason=(
            f"Converged over last {cfg.window} epochs "
            f"(loss_drop={loss_drop:.4f}, score_gain={score_gain:+.4f}, "
            f"corner_drop={corner_drop:+.3f}px)."
        ),
        num_logged_epochs=n,
        best_score=best_score,
        best_corner_mean=best_corner,
        latest_val_loss=latest_val_loss,
        min_val_loss=min_val_loss,
    )


def infer_experiment_from_run_dir(run_dir: Path) -> str | None:
    """Parse `experiment=<name>` from `<run_dir>/.hydra/overrides.yaml`."""
    overrides_file = run_dir / ".hydra" / "overrides.yaml"
    if not overrides_file.is_file():
        return None
    raw = yaml.safe_load(overrides_file.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        for item in raw:
            text = str(item)
            if text.startswith("experiment="):
                return text.split("=", 1)[1].strip()
    return None


def find_latest_train_run_dir(outputs_train_dir: Path) -> Path | None:
    """Find the most recently modified run directory containing checkpoints or tensorboard logs."""
    if not outputs_train_dir.is_dir():
        return None
    candidates: list[tuple[float, Path]] = []
    for ckpt in outputs_train_dir.rglob("last.ckpt"):
        run_dir = ckpt.parent.parent
        candidates.append((ckpt.stat().st_mtime, run_dir))
    for ev in outputs_train_dir.rglob("events.out.tfevents.*"):
        # .../run_dir/tensorboard/version_X/events...
        run_dir = ev.parent.parent.parent
        candidates.append((ev.stat().st_mtime, run_dir))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def _is_armor_train_argv(argv: Sequence[str]) -> bool:
    """Return True only when `argv` is an actual `armor-train` / `armor_vision.train` process.

    Avoids false positives on wrapper shells (`zsh -c "... armor-train ... && av-auto ..."`) or
    `tmux` server command lines whose arguments merely mention `armor-train` as a string.
    """
    args = [arg for arg in argv if arg]
    if not args:
        return False
    exe = Path(args[0]).name
    if exe == "armor-train":
        return True
    if exe.startswith("python"):
        if len(args) >= 2 and (
            Path(args[1]).name == "armor-train"
            or args[1].replace("\\", "/").endswith("armor_vision/train.py")
        ):
            return True
        for idx in range(1, len(args) - 1):
            if args[idx] == "-m" and args[idx + 1] == "armor_vision.train":
                return True
    return False


def _ancestor_pids(pid: int, proc_root: Path = Path("/proc")) -> set[int]:
    """Walk `/proc/<pid>/stat` parent links to collect `pid` and all its ancestors."""
    seen: set[int] = set()
    cur = pid
    while cur > 0 and cur not in seen:
        seen.add(cur)
        try:
            stat_text = (proc_root / str(cur) / "stat").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            break
        _, sep, after_comm = stat_text.rpartition(")")
        if not sep:
            break
        fields = after_comm.split()
        if len(fields) < 2 or not fields[1].isdigit():
            break
        ppid = int(fields[1])
        if ppid == cur:
            break
        cur = ppid
    return seen


def find_active_train_pids() -> list[int]:
    """Return PIDs of currently running `armor-train` processes (excluding self & ancestors)."""
    excluded = _ancestor_pids(os.getpid())
    pids: list[int] = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return pids

    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in excluded:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        argv = [part.decode("utf-8", "ignore") for part in raw.split(b"\x00") if part]
        if _is_armor_train_argv(argv):
            pids.append(pid)
    return sorted(pids)


def wait_for_active_training(run_dir: Path | None, poll_seconds: int = 60) -> None:
    """Block politely until all running `armor-train` processes exit."""
    while True:
        pids = find_active_train_pids()
        if not pids:
            return
        progress = ""
        if run_dir is not None:
            rows = load_run_metrics(run_dir)
            if rows:
                last = rows[-1]
                cur_ep = read_completed_epochs(run_dir, fallback_count=len(rows))
                progress = (
                    f" | epoch={cur_ep} val/loss={last.val_loss:.3f} "
                    f"f1@70={last.val_f1_70:.4f} corner={last.corner_mean:.3f}px"
                )
        log.info("Waiting for active armor-train PID(s) %s%s ...", pids, progress)
        time.sleep(max(5, int(poll_seconds)))


def _run_subprocess(cmd: list[str], cwd: Path, dry_run: bool = False) -> int:
    log.info("CMD: %s", " ".join(cmd))
    if dry_run:
        return 0
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    return int(proc.returncode)


def _find_legacy_xmls() -> list[Path]:
    found: list[Path] = []
    for folder in (
        Path("/data/models/baselines"),
        Path("/data/models/exports"),
        Path("/data/legacy_models"),
    ):
        if folder.is_dir():
            found.extend(sorted(folder.glob("*.xml")))
    return found


def export_and_eval_run(
    run_dir: Path,
    workspace_root: Path,
    do_export: bool = True,
    do_eval: bool = True,
    with_legacy: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export best checkpoint to FP32+INT8 OpenVINO IR and run validation comparison."""
    result: dict[str, Any] = {"run_dir": str(run_dir), "export_ok": None, "eval_ok": None}
    best_ckpt = select_best_checkpoint(run_dir)
    if best_ckpt is None:
        log.warning("No checkpoint found under %s; skipping export/eval.", run_dir)
        return result
    result["best_ckpt"] = str(best_ckpt)

    export_dir = run_dir / "export"
    if do_export:
        rc = _run_subprocess(
            [
                "armor-export",
                f"checkpoint={best_ckpt}",
                "quantize.enable=true",
                f"output_dir={export_dir}",
            ],
            cwd=workspace_root,
            dry_run=dry_run,
        )
        result["export_ok"] = rc == 0
        if rc != 0:
            log.error("Export failed (rc=%d) for %s", rc, best_ckpt)
            return result

    if do_eval and do_export:
        xmls = sorted(export_dir.glob("*.xml")) if not dry_run else [export_dir / "best.xml"]
        if with_legacy:
            xmls.extend(_find_legacy_xmls())
        if xmls:
            eval_dir = run_dir / "eval"
            joined = ",".join(f"'{p}'" for p in xmls)
            rc = _run_subprocess(
                [
                    "armor-eval",
                    f"models=[{joined}]",
                    f"hydra.run.dir={eval_dir}",
                ],
                cwd=workspace_root,
                dry_run=dry_run,
            )
            result["eval_ok"] = rc == 0
            result["eval_dir"] = str(eval_dir)
    return result


def train_until_converged(
    experiment: str,
    run_dir: Path,
    workspace_root: Path,
    conv_cfg: ConvergenceConfig,
    extra_overrides: Sequence[str] = (),
    already_ran_initial: bool = False,
    dry_run: bool = False,
) -> tuple[ConvergenceDecision, int]:
    """Run (or resume) an experiment and keep extending epochs until converged or capped."""
    if not already_ran_initial:
        cmd = [
            "armor-train",
            f"experiment={experiment}",
            f"hydra.run.dir={run_dir}",
            "use_rich_progress=false",
            *extra_overrides,
        ]
        rc = _run_subprocess(cmd, cwd=workspace_root, dry_run=dry_run)
        if rc != 0:
            raise RuntimeError(f"Initial training failed for {experiment} (rc={rc})")

    extensions = 0
    while True:
        metrics = load_run_metrics(run_dir)
        cur_epochs = read_completed_epochs(run_dir, fallback_count=len(metrics))
        decision = assess_convergence(metrics, current_epochs=cur_epochs, cfg=conv_cfg)
        log.info(
            "[%s] Convergence check @ epoch %d: converged=%s | %s",
            experiment,
            decision.current_epochs,
            decision.converged,
            decision.reason,
        )
        if not decision.should_extend or decision.next_max_epochs is None:
            return decision, extensions

        last_ckpt = run_dir / "checkpoints" / "last.ckpt"
        if not last_ckpt.is_file() and not dry_run:
            log.warning("Cannot extend %s: missing %s", experiment, last_ckpt)
            return decision, extensions

        extensions += 1
        cmd = [
            "armor-train",
            f"experiment={experiment}",
            f"resume_from={last_ckpt}",
            f"trainer.max_epochs={decision.next_max_epochs}",
            f"hydra.run.dir={run_dir}",
            "use_rich_progress=false",
            *extra_overrides,
        ]
        rc = _run_subprocess(cmd, cwd=workspace_root, dry_run=dry_run)
        if rc != 0:
            raise RuntimeError(
                f"Extension #{extensions} failed for {experiment} "
                f"(target max_epochs={decision.next_max_epochs}, rc={rc})"
            )
        if dry_run:
            return decision, extensions


def _write_queue_summary(session_dir: Path, records: list[dict[str, Any]]) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "queue_state.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Auto Training Queue Summary",
        "",
        "| Experiment | Status | Epochs | Extensions | Best Score | Best Corner (px) | Reason / Error |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for rec in records:
        dec = rec.get("decision") or {}
        lines.append(
            f"| `{rec['experiment']}` | {rec['status']} | {dec.get('current_epochs', '—')} | "
            f"{rec.get('extensions', 0)} | {dec.get('best_score', 0.0):.4f} | "
            f"{dec.get('best_corner_mean', 999.0):.3f} | "
            f"{rec.get('error') or dec.get('reason', '')} |"
        )
    (session_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="av-auto",
        description=(
            "Watch current training -> auto-extend epochs if not yet converged -> "
            "export/eval -> run queued experiments sequentially."
        ),
    )
    parser.add_argument(
        "--watch-run",
        type=Path,
        default=None,
        help="Existing training run dir to watch/check first (default: auto-detect latest).",
    )
    parser.add_argument(
        "--watch-experiment",
        type=str,
        default=None,
        help="Experiment preset name for --watch-run (auto-inferred from .hydra/overrides.yaml).",
    )
    parser.add_argument(
        "--no-watch",
        action="store_true",
        help="Skip watching/checking the existing run and start directly on --experiments.",
    )
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=list(DEFAULT_EXPERIMENTS),
        help=(
            "Ordered list of experiment presets to run after the current run converges "
            f"(default: {' '.join(DEFAULT_EXPERIMENTS)})."
        ),
    )
    parser.add_argument(
        "--extend-epochs",
        type=int,
        default=40,
        help="Number of epochs to add each time a run has not converged yet (default: 40).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=240,
        help="Hard upper bound on total epochs per experiment (default: 240).",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=15,
        help="Trailing epoch window for convergence check (default: 15).",
    )
    parser.add_argument(
        "--min-loss-drop",
        type=float,
        default=0.025,
        help="Minimum val/loss drop across window to count as still improving (default: 0.025).",
    )
    parser.add_argument(
        "--min-score-gain",
        type=float,
        default=0.002,
        help="Minimum val/score improvement over prior best (default: 0.002).",
    )
    parser.add_argument(
        "--min-corner-drop",
        type=float,
        default=0.025,
        help="Minimum corner_mean_orig_px drop (px) over prior best (default: 0.025).",
    )
    parser.add_argument(
        "--poll-seconds",
        type=int,
        default=60,
        help="Polling interval while waiting for active armor-train PID (default: 60).",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Skip automatic FP32+INT8 OpenVINO export after each experiment converges.",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip automatic validation evaluation after export.",
    )
    parser.add_argument(
        "--no-legacy",
        action="store_true",
        help="Do not include baseline OpenVINO models from /data/models/baselines in eval.",
    )
    parser.add_argument(
        "--extra-override",
        action="append",
        default=[],
        help="Extra Hydra override passed to every armor-train call (repeatable).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Inspect convergence status of the current run and exit without launching anything.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all planned commands without executing training/export/eval.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Abort entire queue immediately if one experiment fails (default: log & continue).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    workspace_root = Path(os.environ.get("ARMOR_VISION_PATH", Path.cwd())).resolve()
    outputs_train = workspace_root / "outputs" / "train"

    conv_cfg = ConvergenceConfig(
        window=int(args.window),
        max_total_epochs=int(args.max_epochs),
        extend_epochs=int(args.extend_epochs),
        min_loss_drop=float(args.min_loss_drop),
        min_score_gain=float(args.min_score_gain),
        min_corner_drop=float(args.min_corner_drop),
    )

    watch_dir: Path | None = None
    if not args.no_watch:
        watch_dir = (
            args.watch_run.expanduser().resolve()
            if args.watch_run is not None
            else find_latest_train_run_dir(outputs_train)
        )

    if args.check_only:
        if watch_dir is None:
            log.info("No training run directory found under %s.", outputs_train)
            return 0
        exp_name = args.watch_experiment or infer_experiment_from_run_dir(watch_dir) or "unknown"
        metrics = load_run_metrics(watch_dir)
        cur_ep = read_completed_epochs(watch_dir, fallback_count=len(metrics))
        dec = assess_convergence(metrics, current_epochs=cur_ep, cfg=conv_cfg)
        active = find_active_train_pids()
        print(
            json.dumps(
                {
                    "watch_dir": str(watch_dir),
                    "experiment": exp_name,
                    "active_train_pids": active,
                    "best_ckpt": str(select_best_checkpoint(watch_dir)),
                    "decision": asdict(dec),
                    "planned_next_experiments": list(args.experiments),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    session_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    session_dir = workspace_root / "outputs" / "auto_queue" / session_ts
    records: list[dict[str, Any]] = []

    # Stage 1: Watch active training run, extend if not converged, then export & eval
    if not args.no_watch and watch_dir is not None:
        watch_exp = args.watch_experiment or infer_experiment_from_run_dir(watch_dir)
        if watch_exp is None:
            log.error(
                "Could not infer experiment name for %s; pass --watch-experiment <name>.",
                watch_dir,
            )
            return 1

        log.info("=== [Stage 0] Watching current run: %s (%s) ===", watch_exp, watch_dir)
        if not args.dry_run:
            wait_for_active_training(watch_dir, poll_seconds=int(args.poll_seconds))

        rec: dict[str, Any] = {
            "experiment": watch_exp,
            "run_dir": str(watch_dir),
            "status": "running",
            "extensions": 0,
        }
        records.append(rec)
        _write_queue_summary(session_dir, records)

        try:
            decision, exts = train_until_converged(
                experiment=watch_exp,
                run_dir=watch_dir,
                workspace_root=workspace_root,
                conv_cfg=conv_cfg,
                extra_overrides=args.extra_override,
                already_ran_initial=True,
                dry_run=bool(args.dry_run),
            )
            rec["decision"] = asdict(decision)
            rec["extensions"] = exts
            rec["post"] = export_and_eval_run(
                run_dir=watch_dir,
                workspace_root=workspace_root,
                do_export=not args.no_export,
                do_eval=not args.no_eval,
                with_legacy=not args.no_legacy,
                dry_run=bool(args.dry_run),
            )
            rec["status"] = "done"
        except Exception as exc:
            log.exception("Failed while finishing watched run %s", watch_exp)
            rec["status"] = "failed"
            rec["error"] = str(exc)
            _write_queue_summary(session_dir, records)
            if args.stop_on_error:
                return 1
        _write_queue_summary(session_dir, records)

    # Stage 2: Sequentially execute queued experiments
    for idx, exp in enumerate(args.experiments, start=1):
        exp_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        exp_run_dir = outputs_train / exp / exp_ts
        log.info(
            "=== [Queue %d/%d] Starting experiment: %s -> %s ===",
            idx,
            len(args.experiments),
            exp,
            exp_run_dir,
        )
        rec = {
            "experiment": exp,
            "run_dir": str(exp_run_dir),
            "status": "running",
            "extensions": 0,
        }
        records.append(rec)
        _write_queue_summary(session_dir, records)

        try:
            decision, exts = train_until_converged(
                experiment=exp,
                run_dir=exp_run_dir,
                workspace_root=workspace_root,
                conv_cfg=conv_cfg,
                extra_overrides=args.extra_override,
                already_ran_initial=False,
                dry_run=bool(args.dry_run),
            )
            rec["decision"] = asdict(decision)
            rec["extensions"] = exts
            rec["post"] = export_and_eval_run(
                run_dir=exp_run_dir,
                workspace_root=workspace_root,
                do_export=not args.no_export,
                do_eval=not args.no_eval,
                with_legacy=not args.no_legacy,
                dry_run=bool(args.dry_run),
            )
            rec["status"] = "done"
        except Exception as exc:
            log.exception("Experiment %s failed", exp)
            rec["status"] = "failed"
            rec["error"] = str(exc)
            _write_queue_summary(session_dir, records)
            if args.stop_on_error:
                return 1
        _write_queue_summary(session_dir, records)

    log.info("Auto queue finished! Summary saved to %s/summary.md", session_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
