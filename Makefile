# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
PYTHON ?= python3
export PYTHONDONTWRITEBYTECODE := 1
export PYTHONPATH := $(CURDIR)/src
.PHONY: reproduce test verify playground quick check
.NOTPARALLEL: check
reproduce:
	$(PYTHON) -S reproduce.py --mode deterministic --offline --out results/cpu
test:
	$(PYTHON) -m unittest discover -s tests -v
verify:
	$(PYTHON) -S -m twin_odometer verify results/cpu/sample_receipts/p062.json
	$(PYTHON) -S -m twin_odometer verify results/cpu/sample_receipts/p066.json
playground:
	$(PYTHON) -S scripts/build_playground.py
	node --test tests/test_js_verifier.mjs
quick:
	$(PYTHON) -S reproduce.py --mode deterministic --offline --quick --out results/quick
check: test reproduce verify playground
