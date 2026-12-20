PYTHON ?= python
RUNS ?= runs
OUT ?= results

.PHONY: test lint train pilot e1 e2 e3 e4 e5 e6 side report quick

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

e5:
	$(PYTHON) scripts/e5_density.py --runs-dir $(RUNS) --out $(OUT)
	$(PYTHON) scripts/e5_rk_check.py --runs-dir $(RUNS) --out $(OUT)

e6:
	$(PYTHON) scripts/e6_ablation.py --runs-dir $(RUNS) --out $(OUT)

side:
	$(PYTHON) scripts/train_flows.py --d 16 --models gauss,k2 --n-train 100000 --seeds 0,1,2 --runs-dir $(RUNS) --out $(OUT)/d16
	$(PYTHON) scripts/e1_calibration.py --d 16 --models gauss,k2 --n-train 100000 --seeds 0,1,2 --runs-dir $(RUNS) --out $(OUT)/d16
	$(PYTHON) scripts/train_flows.py --models gauss,k2 --n-train 1000000 --seeds 0,1,2 --runs-dir $(RUNS) --out $(OUT)/n1e6
	$(PYTHON) scripts/e1_calibration.py --models gauss,k2 --n-train 1000000 --seeds 0,1,2 --runs-dir $(RUNS) --out $(OUT)/n1e6
	$(PYTHON) scripts/report.py --results $(OUT)/d16
	$(PYTHON) scripts/report.py --results $(OUT)/n1e6

report:
	$(PYTHON) scripts/report.py --results $(OUT) --figures
	$(PYTHON) scripts/update_readme.py --results $(OUT)

quick:
	$(PYTHON) scripts/e1_calibration.py --quick --runs-dir /tmp/ct_runs --out /tmp/ct_out
