PYTHON ?= python
RUNS ?= runs
OUT ?= results

.PHONY: test lint train pilot e1 e2 e3 e4 report quick

test:
	$(PYTHON) -m pytest -q

lint:
	ruff check .
	ruff format --check .

pilot:
	$(PYTHON) scripts/pilot_validation.py --runs-dir $(RUNS)_pilot --out $(OUT)

train:
	$(PYTHON) scripts/train_flows.py --runs-dir $(RUNS) --out $(OUT)

e1:
	$(PYTHON) scripts/e1_calibration.py --runs-dir $(RUNS) --out $(OUT)

e2:
	$(PYTHON) scripts/e2_budget.py --runs-dir $(RUNS) --out $(OUT)

e3:
	$(PYTHON) scripts/e3_power.py --runs-dir $(RUNS) --out $(OUT)

e4:
	$(PYTHON) scripts/e4_shift.py --runs-dir $(RUNS) --out $(OUT)

report:
	$(PYTHON) scripts/report.py --results $(OUT) --figures

quick:
	$(PYTHON) scripts/e1_calibration.py --quick --runs-dir /tmp/ct_runs --out /tmp/ct_out
