PYTHON ?= python
DATA ?= data
HF_REPO ?=
CACHE ?= .cache
export OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1
ARGS = --data "$(DATA)" --cache "$(CACHE)" $(if $(HF_REPO),--hf-repo "$(HF_REPO)")

.PHONY: install test reproduce validate
install:
	$(PYTHON) -c "import tomllib,subprocess,sys; p=tomllib.load(open('requirements.toml','rb'))['project']; subprocess.check_call([sys.executable,'-m','pip','install',*p['dependencies'],*p['optional-dependencies']['dev']])"

test:
	$(PYTHON) -m pytest -q tests
	$(PYTHON) -m ruff check agents tests

validate: test
	$(PYTHON) -m agents.campaign_auditor.evaluate $(ARGS) --validate-only

reproduce: test
	$(PYTHON) -m agents.campaign_auditor.evaluate $(ARGS)
	$(PYTHON) -m tests.verify_exports
