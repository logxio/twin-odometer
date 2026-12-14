#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run directly from a clean checkout, without installation or dependencies."""
import sys
if sys.version_info < (3, 10):
    sys.stderr.write(f"TwinOdometer requires Python 3.10 or newer (found {sys.version.split()[0]}).\n")
    raise SystemExit(2)
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import argparse
import json
from twin_odometer.experiments import run_all_experiments


def reproduction_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('deterministic',), default='deterministic')
    parser.add_argument('--offline', action='store_true', help='Deny all socket operations process-wide')
    parser.add_argument('--out', default='results/cpu', help='Directory for reports and receipts')
    parser.add_argument('--quick', action='store_true', help='25 rather than 100 frontier points per mechanism')
    args = parser.parse_args(argv)
    summary = run_all_experiments(args.out, quick=args.quick, offline=args.offline)
    print(json.dumps({key: summary[key] for key in
          ('all_gates_passed', 'gates_passed', 'gates_total', 'runtime_seconds', 'peak_rss_mib')}, sort_keys=True))
    return 0


if __name__=='__main__':
    raise SystemExit(reproduction_main())
