"""Unit tests for auto_queue convergence judge, checkpoint selection, and run inference."""

from __future__ import annotations

from pathlib import Path

from armor_vision.auto_queue import (
    ConvergenceConfig,
    EpochMetrics,
    _is_armor_train_argv,
    assess_convergence,
    infer_experiment_from_run_dir,
    select_best_checkpoint,
)


def _make_curve(
    val_losses: list[float],
    val_scores: list[float],
    corner_means: list[float],
) -> list[EpochMetrics]:
    return [
        EpochMetrics(
            step=(i + 1) * 100,
            val_loss=vl,
            val_score=vs,
            val_f1_70=min(1.0, vs + 0.01 * cm),
            corner_mean=cm,
            corner_p95=cm * 2.2,
        )
        for i, (vl, vs, cm) in enumerate(zip(val_losses, val_scores, corner_means, strict=True))
    ]


def test_assess_convergence_extends_when_still_improving():
    # 40 epochs with steady improvement across the last 15 epochs
    losses = [4.0 - 0.04 * i for i in range(40)]
    scores = [0.80 + 0.004 * i for i in range(40)]
    corners = [2.5 - 0.03 * i for i in range(40)]
    metrics = _make_curve(losses, scores, corners)

    cfg = ConvergenceConfig(window=15, extend_epochs=40, max_total_epochs=240)
    dec = assess_convergence(metrics, current_epochs=120, cfg=cfg)
    assert not dec.converged
    assert dec.should_extend
    assert dec.next_max_epochs == 160


def test_assess_convergence_stops_when_plateaued():
    # First 25 epochs reach plateau (score=0.950, corner=1.25, loss=2.50), last 15 epochs flat
    losses = [4.0 - 0.0625 * i for i in range(25)] + [2.50 + 0.001 * (i % 3) for i in range(15)]
    scores = [0.80 + 0.00625 * i for i in range(25)] + [0.950 + 0.0002 * (i % 2) for i in range(15)]
    corners = [2.5 - 0.05208 * i for i in range(25)] + [1.25 - 0.002 * (i % 2) for i in range(15)]
    metrics = _make_curve(losses, scores, corners)

    cfg = ConvergenceConfig(window=15, extend_epochs=40, max_total_epochs=240)
    dec = assess_convergence(metrics, current_epochs=120, cfg=cfg)
    assert dec.converged
    assert not dec.should_extend
    assert dec.next_max_epochs is None


def test_assess_convergence_stops_on_overfitting_and_max_cap():
    # Loss drops to 2.20 then rises to 2.35 (overfitting > +0.03 tolerance)
    losses = [3.5 - 0.05 * i for i in range(26)] + [2.20 + 0.015 * i for i in range(14)]
    scores = [0.90 + 0.002 * i for i in range(40)]
    corners = [1.5 - 0.01 * i for i in range(40)]
    metrics = _make_curve(losses, scores, corners)

    cfg = ConvergenceConfig(window=15, overfit_loss_tol=0.03, max_total_epochs=240)
    dec_overfit = assess_convergence(metrics, current_epochs=120, cfg=cfg)
    assert dec_overfit.converged
    assert not dec_overfit.should_extend

    # Cap check even if still improving
    good_losses = [4.0 - 0.05 * i for i in range(40)]
    dec_cap = assess_convergence(_make_curve(good_losses, scores, corners), 240, cfg)
    assert dec_cap.converged
    assert not dec_cap.should_extend
    assert "max_total_epochs" in dec_cap.reason


def test_select_best_checkpoint_and_infer_experiment(tmp_path: Path):
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "epoch020-f1_0.9500-err_1.500.ckpt").write_bytes(b"a")
    best = ckpt_dir / "epoch053-f1_0.9740-err_1.019.ckpt"
    best.write_bytes(b"b")
    (ckpt_dir / "epoch060-f1_0.9700-err_1.050.ckpt").write_bytes(b"c")
    (ckpt_dir / "last.ckpt").write_bytes(b"d")

    assert select_best_checkpoint(tmp_path) == best

    hydra_dir = tmp_path / ".hydra"
    hydra_dir.mkdir()
    (hydra_dir / "overrides.yaml").write_text(
        "- experiment=phase1_hgnetv2_b0\n- resume_from=foo.ckpt\n",
        encoding="utf-8",
    )
    assert infer_experiment_from_run_dir(tmp_path) == "phase1_hgnetv2_b0"


def test_is_armor_train_argv_ignores_wrapper_shells_and_tmux():
    assert _is_armor_train_argv(["/opt/conda/bin/python3.11", "/opt/conda/bin/armor-train"])
    assert _is_armor_train_argv(["python3", "-m", "armor_vision.train", "experiment=foo"])
    assert _is_armor_train_argv(["armor-train", "experiment=foo"])
    assert _is_armor_train_argv(["python", "/workspace/src/armor_vision/train.py"])

    # Wrapper shells / tmux / auto_queue itself must NEVER match
    assert not _is_armor_train_argv(["zsh", "-c", "armor-train experiment=foo && av-auto"])
    assert not _is_armor_train_argv(["tmux", "new-session", "-d", "armor-train && av-auto"])
    assert not _is_armor_train_argv(
        ["python3", "-m", "armor_vision.auto_queue", "--watch-experiment", "foo"]
    )
    assert not _is_armor_train_argv([])
