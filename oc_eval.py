import os
import json
import subprocess
from pathlib import Path
import tempfile


def read_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def measure_coverage(source_code: str, tests_code: str, timeout: int = 10):
    """
    주어진 source_code + tests_code 에 대해 pytest-cov를 실행하고
    line / branch coverage (0~1 사이 실수)를 반환합니다.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # 코드 저장
        (tmpdir / "under_test.py").write_text(source_code, encoding="utf-8")

        # 테스트 코드 저장
        full_test_code = "from under_test import Solution\n\n" + tests_code
        (tmpdir / "test_generated.py").write_text(full_test_code, encoding="utf-8")

        cmd = [
            "pytest",
            "--maxfail=1",
            "--disable-warnings",
            "-q",
            "--cov=under_test",
            "--cov-branch",
            "--cov-report=json",
            "test_generated.py",
        ]

        result = subprocess.run(
            cmd,
            cwd=tmpdir,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        cov_path = tmpdir / "coverage.json"
        if not cov_path.exists():
            # 실패한 케이스는 0 처리 (stderr는 필요하면 print)
            print("Pytest 실패, stderr:")
            print(result.stderr)
            return 0.0, 0.0

        cov = json.loads(cov_path.read_text(encoding="utf-8"))
        totals = cov.get("totals", {})

        num_lines = totals.get("num_statements", 0)
        covered_lines = totals.get("covered_statements", 0)
        num_branches = totals.get("num_branches", 0)
        covered_branches = totals.get("covered_branches", 0)

        line_cov = covered_lines / num_lines if num_lines > 0 else 1.0
        branch_cov = covered_branches / num_branches if num_branches > 0 else 1.0

        return line_cov, branch_cov


def compute_cov_metrics(jsonl_path: str, ks=(1, 2, 5)):
    """
    intelligent_tests_*.jsonl 을 읽어 cov@k(line/branch)와 평균(line/branch)을 계산합니다.
    """
    items = read_jsonl(jsonl_path)
    n_items = len(items)

    # k별로 문제별 coverage 기록
    line_per_k = {k: [] for k in ks}
    branch_per_k = {k: [] for k in ks}

    avg_line_list = []    # 전체 테스트(모든 generated_tests 사용)
    avg_branch_list = []

    for idx, item in enumerate(items):
        source_code = item["code"]
        tests_list = item["generated_tests"]

        if not tests_list:
            continue

        # 전체 테스트 사용 시 coverage (Average 용)
        all_tests_code = "\n\n".join(tests_list)
        line_all, branch_all = measure_coverage(source_code, all_tests_code)
        avg_line_list.append(line_all)
        avg_branch_list.append(branch_all)

        # cov@k (테스트 상위 k개 사용)
        for k in ks:
            if len(tests_list) == 0:
                continue

            use_cnt = min(k, len(tests_list))
            tests_code_k = "\n\n".join(tests_list[:use_cnt])

            line_k, branch_k = measure_coverage(source_code, tests_code_k)
            line_per_k[k].append(line_k)
            branch_per_k[k].append(branch_k)

        print(f"[{idx+1}/{n_items}] func={item['func_name']} 처리 완료")

    metrics = {}

    # k별 평균
    for k in ks:
        if line_per_k[k]:
            metrics[f"line coverage@{k}"] = sum(line_per_k[k]) / len(line_per_k[k])
            metrics[f"branch coverage@{k}"] = sum(branch_per_k[k]) / len(branch_per_k[k])
        else:
            metrics[f"line coverage@{k}"] = 0.0
            metrics[f"branch coverage@{k}"] = 0.0

    # 전체 평균
    if avg_line_list:
        metrics["Average Line Coverage"] = sum(avg_line_list) / len(avg_line_list)
        metrics["Average Branch Coverage"] = sum(avg_branch_list) / len(avg_branch_list)
    else:
        metrics["Average Line Coverage"] = 0.0
        metrics["Average Branch Coverage"] = 0.0

    metrics["num_tasks"] = n_items
    return metrics


if __name__ == "__main__":
    # 파일 경로만 맞게 변경해서 사용하시면 됩니다.
    jsonl_path = "./orchestrator_results/intelligent_tests_CodeQwen1.5-7B-Chat-1.jsonl"

    metrics = compute_cov_metrics(jsonl_path, ks=(1, 2, 5))

    print("\n--- Coverage Metrics (ratio, 0~1) ---")
    for k in ("line coverage@1", "branch coverage@1",
              "line coverage@2", "branch coverage@2",
              "line coverage@5", "branch coverage@5",
              "Average Line Coverage", "Average Branch Coverage"):
        print(f"{k}: {metrics[k]:.6f}")

    print(f"num_tasks: {metrics['num_tasks']}")