PYTHON ?= python3
export PYTHONPATH := src

.PHONY: test demo cli

test:
	$(PYTHON) -m pytest tests/ -q

demo:
	$(PYTHON) examples/demo.py

cli:
	$(PYTHON) -m batchnorm_lab.cli
