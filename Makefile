.PHONY: build shell test lint format typecheck check hooks train eval export tb clean-outputs

COMPOSE := docker compose
RUN := $(COMPOSE) run --rm armor-vision

build:
	$(COMPOSE) build

shell:
	$(RUN) bash

test:
	$(RUN) pytest -v

lint:
	$(RUN) sh -c "ruff check src tests && ruff format --check src tests"

format:
	$(RUN) sh -c "ruff check --fix src tests && ruff format src tests"

typecheck:
	$(RUN) basedpyright

check:
	$(RUN) sh -c "ruff check src tests && ruff format --check src tests && basedpyright"

hooks:
	$(RUN) pre-commit install

# Example: make train ARGS="experiment=baseline_mvp trainer.max_epochs=100"
train:
	$(RUN) armor-train $(ARGS)

# Example: make eval ARGS="models=[outputs/best.xml] conf_thresholds=[0.25,0.50,0.70]"
eval:
	$(RUN) armor-eval $(ARGS)

# Example: make export ARGS="checkpoint=outputs/best.ckpt quantize.enable=true"
export:
	$(RUN) armor-export $(ARGS)

tb:
	$(COMPOSE) --profile tb up tensorboard

clean-outputs:
	rm -rf outputs/*
