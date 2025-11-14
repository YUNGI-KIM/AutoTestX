# eval_from_single_generate_cov.py
"""
Compute line/branch cov@k by reusing the exact coverage routine from single_generate.py,
with tqdm progress bars.

Usage:
  python eval_from_single_generate_cov.py \
      --path orchestrator_results/run_YYYYmmdd_HHMMSS/cov_tests_CodeQwen1.5-7B-Chat.jsonl \
      --ks 1 2 5 --seed 42 --timeout 120 --pbar-detail \
      --per_problem_csv covk_per_problem.csv --summary_csv covk_summary.csv
"""

import os
import json
import csv
import shutil
import random
import tempfile
import subprocess
from pathlib import Path
from argparse import ArgumentParser
from datetime import datetime
from tqdm import tqdm  # ← progress bar

# ----------------- Utils -----------------
def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)

# ----------------- Coverage (ported from single_generate.py) -----------------
def _find_under_test_entry(files_dict: dict):
    if "under_test.py" in files_dict:
        return files_dict["under_test.py"]
    for k, v in files_dict.items():
        if k.endswith("/under_test.py") or k.endswith("\\under_test.py"):
            return v
    return {}

def run_pytest_cov(source_code: str, tests_code: str,
                   temp_dir: str | None = None, keep_tmp: bool = False,
                   timeout: int = 120) -> dict:
    own_temp = False
    if temp_dir is None:
        temp_dir = tempfile.mkdtemp(prefix="covrun_eval_")
        own_temp = True
    else:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        os.makedirs(temp_dir, exist_ok=True)

    try:
        p_under = Path(temp_dir) / "under_test.py"
        p_test = Path(temp_dir) / "test_generated.py"
        p_under.write_text(source_code, encoding="utf-8")

        glue = (
            "try:\n"
            "    from under_test import Solution as _TargetClass\n"
            "except Exception:\n"
            "    _TargetClass = None\n"
            "try:\n"
            "    from under_test import *\n"
            "except Exception:\n"
            "    pass\n"
        )
        p_test.write_text(glue + "\n" + tests_code, encoding="utf-8")

        env = os.environ.copy()
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        env["PYTEST_ADDOPTS"] = "-q -p pytest_cov"
        env["COVERAGE_FILE"] = str(Path(temp_dir) / ".coverage")

        cmd = [
            "pytest","-p","pytest_cov",
            "--cov=under_test","--cov-branch",
            "--cov-report=json:coverage.json","test_generated.py",
        ]
        res = subprocess.run(cmd, cwd=temp_dir, capture_output=True, text=True,
                             timeout=timeout, env=env)

        cov_json = Path(temp_dir) / "coverage.json"
        if not cov_json.exists():
            run1 = subprocess.run(
                ["coverage","run","-m","pytest","-q","test_generated.py"],
                cwd=temp_dir, capture_output=True, text=True, timeout=timeout, env=env
            )
            run2 = subprocess.run(
                ["coverage","json","-o","coverage.json"],
                cwd=temp_dir, capture_output=True, text=True, timeout=60, env=env
            )
            if not cov_json.exists():
                return {
                    "error": f"pytest rc={res.returncode}\n{res.stderr}\n"
                             f"coverage run rc={run1.returncode}\n{run1.stderr}\n"
                             f"coverage json rc={run2.returncode}\n{run2.stderr}\n",
                    "branch_cov": 0.0,
                    "line_cov": 0.0,
                    "missing_branches": [],
                    "missing_lines": [],
                    "raw_totals": {},
                    "tmp_dir": temp_dir,
                }

        data = json.loads(cov_json.read_text(encoding="utf-8"))
        totals = data.get("totals", {})
        files = data.get("files", {})
        ut = _find_under_test_entry(files)

        num_br = float(totals.get("num_branches", 0) or 0)
        cov_br = float(totals.get("covered_branches", 0) or 0)
        branch_cov = (cov_br / num_br) if num_br > 0 else 1.0

        num_stmts = float(totals.get("num_statements", 0) or 0)
        cov_lines = float(totals.get("covered_lines", 0) or 0)
        line_cov = (cov_lines / num_stmts) if num_stmts > 0 else 1.0

        mb_raw = ut.get("missing_branches", []) or []
        missing_branches = []
        for item in mb_raw:
            try:
                if isinstance(item, (list, tuple)):
                    missing_branches.append(int(item[0]))
                else:
                    missing_branches.append(int(item))
            except Exception:
                continue
        missing_branches = sorted(set(missing_branches))

        ml_raw = ut.get("missing_lines", []) or []
        missing_lines = sorted({int(x if not isinstance(x, (list, tuple)) else x[0]) for x in ml_raw}) if ml_raw else []

        if keep_tmp:
            snap_dir = Path.cwd() / "cov_eval_snapshots"
            snap_dir.mkdir(exist_ok=True, parents=True)
            shutil.copy2(cov_json, snap_dir / f"coverage_{Path(temp_dir).name}.json")

        return {
            "branch_cov": branch_cov,
            "line_cov": line_cov,
            "missing_branches": missing_branches,
            "missing_lines": missing_lines,
            "raw_totals": totals,
            "tmp_dir": temp_dir,
        }

    except subprocess.TimeoutExpired:
        return {
            "error": "pytest/coverage timed out",
            "branch_cov": 0.0,
            "line_cov": 0.0,
            "missing_branches": [],
            "missing_lines": [],
            "raw_totals": {},
            "tmp_dir": temp_dir,
        }
    finally:
        if not keep_tmp and own_temp and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)

# ----------------- cov@k using single_generate-like coverage -----------------
def build_suite_from_k(snippets, k, rnd):
    pool = [s for s in snippets if isinstance(s, str) and s.strip()]
    if not pool:
        return ""
    rnd.shuffle(pool)
    chosen = pool[:k] if len(pool) >= k else pool
    return "\n\n".join(chosen)

def eval_cov_at_k_for_problem(code, snippets, ks, seed, timeout, keep_tmp, pbar=None):
    rnd = random.Random(seed)
    results = {}
    ks_iter = ks
    if pbar is not None:
        ks_iter = pbar  # child tqdm passed in
    for k in ks_iter:
        suite = build_suite_from_k(snippets, k, rnd)
        if not suite.strip():
            results[k] = {"line_cov": 0.0, "branch_cov": 0.0}
        else:
            cov = run_pytest_cov(code, suite, keep_tmp=keep_tmp, timeout=timeout)
            results[k] = {"line_cov": cov["line_cov"], "branch_cov": cov["branch_cov"]}
        if pbar is not None:
            pbar.update(1)
    return results

# ----------------- Main -----------------
def main():
    ap = ArgumentParser()
    ap.add_argument("--path", type=str, required=True, help="Path to cov_tests_*.jsonl")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 5])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--keep_tmp", action="store_true")
    ap.add_argument("--per_problem_csv", type=str, default=None)
    ap.add_argument("--summary_csv", type=str, default=None)
    ap.add_argument("--pbar-detail", action="store_true",
                    help="Show per-problem inner progress bars for ks sampling")
    args = ap.parse_args()

    rows = read_jsonl(args.path)
    n = len(rows)
    if n == 0:
        print("No rows.")
        return

    per_problem = []

    # OUTER progress bar over problems
    with tqdm(total=n, desc="Computing cov@k", unit="problem", dynamic_ncols=True, mininterval=0.2) as outer:
        for row in rows:
            code = row.get("code", "")
            tests = row.get("generated_tests", []) or []
            meta = {"task_num": row.get("task_num", ""), "func_name": row.get("func_name", "")}

            if args.pbar_detail:
                # INNER progress bar over ks for this problem
                with tqdm(total=len(args.ks), desc=f"[{meta['func_name'] or meta['task_num']}] ks",
                          leave=False, unit="k", dynamic_ncols=True, mininterval=0.1) as inner:
                    covk = eval_cov_at_k_for_problem(
                        code, tests, args.ks, seed=args.seed, timeout=args.timeout,
                        keep_tmp=args.keep_tmp, pbar=inner
                    )
            else:
                covk = eval_cov_at_k_for_problem(
                    code, tests, args.ks, seed=args.seed, timeout=args.timeout,
                    keep_tmp=args.keep_tmp, pbar=None
                )

            for k in args.ks:
                meta[f"line_cov@{k}"] = covk.get(k, {}).get("line_cov", 0.0)
                meta[f"branch_cov@{k}"] = covk.get(k, {}).get("branch_cov", 0.0)
            per_problem.append(meta)
            outer.update(1)

    # Print averages
    print("\n--- cov@k Averages over problems ---")
    for k in args.ks:
        avg_line = sum(m.get(f"line_cov@{k}", 0.0) for m in per_problem) / n
        avg_branch = sum(m.get(f"branch_cov@{k}", 0.0) for m in per_problem) / n
        print(f"line coverage@{k} {avg_line}")
        print(f"branch coverage@{k} {avg_branch}")

    # Optional CSVs
    if args.per_problem_csv:
        header = ["task_num", "func_name"]
        for k in args.ks:
            header += [f"line_cov@{k}", f"branch_cov@{k}"]
        rows_out = []
        for m in per_problem:
            row = [m.get("task_num",""), m.get("func_name","")]
            for k in args.ks:
                row += [m.get(f"line_cov@{k}",0.0), m.get(f"branch_cov@{k}",0.0)]
            rows_out.append(row)
        write_csv(args.per_problem_csv, header, rows_out)

    if args.summary_csv:
        header = ["metric"] + [f"@{k}" for k in args.ks]
        rows_out = []
        rows_out.append(["line_avg"] + [
            sum(m.get(f"line_cov@{k}", 0.0) for m in per_problem) / n for k in args.ks
        ])
        rows_out.append(["branch_avg"] + [
            sum(m.get(f"branch_cov@{k}", 0.0) for m in per_problem) / n for k in args.ks
        ])
        write_csv(args.summary_csv, header, rows_out)

if __name__ == "__main__":
    main()