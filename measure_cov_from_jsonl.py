#!/usr/bin/env python
import argparse
import json
import os
import tempfile
from statistics import mean

import coverage


def measure_record(rec, work_dir):
    """
    rec: {
      "task_num": int,
      "func_name": str,
      "code": str,
      "generated_tests": [str, ...],
      ...
    }
    work_dir: 임시 작업 디렉토리 (실제 .py 파일을 생성할 위치)
    """

    task_num = rec["task_num"]
    func_name = rec["func_name"]
    filename = f"task_{task_num}_{func_name}.py"
    file_path = os.path.join(work_dir, filename)

    code = rec["code"]
    tests = rec.get("generated_tests") or []
    tests = [t for t in tests if t and t.strip()]

    if not tests:
        return {
            "task_num": task_num,
            "func_name": func_name,
            "line_cov": None,
            "branch_cov": None,
            "n_tests": 0,
            "error": "no tests",
        }

    combined = code + "\n\n" + "\n\n".join(tests)

    # 실제 파일로 저장
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(combined)

    # TestEval의 .coveragerc를 무시하기 위해 config_file=False 사용
    cov = coverage.Coverage(
        branch=True,
        config_file=False,
        source=[work_dir],  # 임시 디렉토리만 측정
    )
    cov.erase()
    cov.start()

    ns = {}
    error_msg = None

    try:
        compiled = compile(combined, file_path, "exec")
        exec(compiled, ns)

        # pytest 없이 test_* 함수 직접 호출
        test_funcs = [
            (name, obj)
            for name, obj in ns.items()
            if callable(obj) and name.startswith("test_")
        ]

        for name, fn in test_funcs:
            try:
                fn()
            except Exception:
                # 개별 테스트 실패는 커버리지만 보고 싶으면 무시
                pass

    except Exception as e:
        error_msg = f"exec error: {e}"

    cov.stop()

    if error_msg is not None:
        cov.erase()
        return {
            "task_num": task_num,
            "func_name": func_name,
            "line_cov": None,
            "branch_cov": None,
            "n_tests": len(tests),
            "error": error_msg,
        }

    # json_report로 요약 정보 가져오기 (line/branch 모두 포함)
    try:
        with tempfile.NamedTemporaryFile(
            dir=work_dir, suffix=".json", delete=False
        ) as tmp:
            json_path = tmp.name

        cov.json_report(outfile=json_path)

        with open(json_path, "r", encoding="utf-8") as jf:
            report = json.load(jf)

        files_info = report.get("files", {})
        if not files_info:
            return {
                "task_num": task_num,
                "func_name": func_name,
                "line_cov": None,
                "branch_cov": None,
                "n_tests": len(tests),
                "error": "no coverage data (json files empty)",
            }

        # 이번 실행에서는 한 파일만 측정하고 있으니 첫 번째 항목 사용
        summary = next(iter(files_info.values()))["summary"]

        num_statements = summary.get("num_statements", 0)
        covered_lines = summary.get("covered_lines", 0)
        num_branches = summary.get("num_branches", 0)
        covered_branches = summary.get("covered_branches", 0)

        line_cov = (
            covered_lines / num_statements if num_statements > 0 else None
        )
        branch_cov = (
            covered_branches / num_branches if num_branches > 0 else None
        )

    except Exception as e:
        return {
            "task_num": task_num,
            "func_name": func_name,
            "line_cov": None,
            "branch_cov": None,
            "n_tests": len(tests),
            "error": f"json_report error: {e}",
        }
    finally:
        try:
            if os.path.exists(json_path):
                os.remove(json_path)
        except Exception:
            pass

    return {
        "task_num": task_num,
        "func_name": func_name,
        "line_cov": line_cov,
        "branch_cov": branch_cov,
        "n_tests": len(tests),
        "error": None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path",
        type=str,
        required=True,
        help="intelligent_tests_*.jsonl 파일 경로",
    )
    args = parser.parse_args()

    path = args.path
    assert os.path.exists(path), f"File not found: {path}"

    results = []

    # 임시 디렉토리 안에서 문제별 .py 파일 생성
    with tempfile.TemporaryDirectory() as work_dir:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                res = measure_record(rec, work_dir)
                results.append(res)

    # per-task 결과 출력
    print("=== Per-task coverage ===")
    for r in results:
        tn = r["task_num"]
        fn = r["func_name"]
        lc = r["line_cov"]
        bc = r["branch_cov"]
        err = r["error"]
        n_tests = r["n_tests"]

        if err:
            print(
                f"[task {tn:4d} | {fn:30s}] tests={n_tests:2d} "
                f"ERROR: {err}"
            )
        else:
            print(
                f"[task {tn:4d} | {fn:30s}] tests={n_tests:2d} "
                f"line={lc:.4f}  branch={bc:.4f}"
            )

    # 집계
    valid_line = [r["line_cov"] for r in results if r["line_cov"] is not None]
    valid_branch = [r["branch_cov"] for r in results if r["branch_cov"] is not None]

    print("\n=== Summary ===")
    print(f"#tasks (line cov available):   {len(valid_line)}")
    print(f"#tasks (branch cov available): {len(valid_branch)}")

    if valid_line:
        print(f"Average line coverage:   {mean(valid_line):.6f}")
    if valid_branch:
        print(f"Average branch coverage: {mean(valid_branch):.6f}")


if __name__ == "__main__":
    main()