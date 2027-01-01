PYTHON ?= python
DATA ?= data
HF_REPO ?=
CACHE ?= .cache
ROOT ?= artifacts
FREEZE ?= $(shell git log -1 --format=%H -- artifacts/calibration.json)
export PYTHONPATH := ../..:$(PYTHONPATH)
export OPENBLAS_NUM_THREADS := 2
export OMP_NUM_THREADS := 4
ARGS = --data "$(DATA)" --cache "$(CACHE)" --root "$(ROOT)" $(if $(HF_REPO),--repo "$(HF_REPO)") $(if $(MINI),--mini "$(MINI)") $(if $(GGUF),--gguf "$(GGUF)")
run = $(PYTHON) -m agents.influencer_intel
.PHONY: validate encode llm train plan test post check reproduce
validate encode llm train plan post:
	$(run) $@ $(ARGS)
test:
	$(run) test $(ARGS) --freeze "$(FREEZE)"
check:
	$(PYTHON) -m pytest -q test_agent.py
reproduce:
	$(MAKE) check
	$(MAKE) validate
	$(MAKE) encode
	$(MAKE) llm
	$(MAKE) train
	$(MAKE) plan
	$(MAKE) test
