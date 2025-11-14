# compute_cov_at_k.py
import os, sys, json, shutil, random
from pathlib import Path
from argparse import ArgumentParser
from tqdm import tqdm
import subprocess

def run_pytest(cmd_args, cwd=None, timeout=60):
    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    base = [sys.executable, "-m", "pytest", "-q", "--maxfail=1", "--disable-warnings", "--cache-clear"]
    try:
        return subprocess.run(base + list(cmd_args), cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(base + list(cmd_args), returncode=124, stdout=e.stdout or "",
                                           stderr=(e.stderr or "") + "\n[TIMEOUT 60s]")

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def coverage_at_k_sample(passed_tests_paths, k, timeout=60):
    if not passed_tests_paths:
        return {'line_cov': 0.0, 'branch_cov': 0.0}
    if os.path.exists('coverage.json'):
        try: os.remove('coverage.json')
        except OSError: pass
    random.shuffle(passed_tests_paths)
    group = passed_tests_paths[:k]
    cmd = ["-p", "pytest_cov", "--cov=under_test", "--cov-branch", "--cov-report=json:coverage.json"] + group
    res = run_pytest(cmd, cwd=None, timeout=timeout)
    if res.returncode not in (0, 1) or not os.path.exists('coverage.json'):
        return {'line_cov': 0.0, 'branch_cov': 0.0}
    try:
        cov = json.load(open('coverage.json', 'r', encoding='utf-8'))
    except Exception:
        return {'line_cov': 0.0, 'branch_cov': 0.0}
    t = cov.get('totals', {})
    total_stmt = t.get('num_statements', t.get('statements', 0))
    covered_stmt = t.get('covered_lines', t.get('covered_statements', 0))
    total_branch = t.get('num_branches', t.get('branches', 0))
    covered_branch = t.get('covered_branches', t.get('covered_branches', 0))
    line_cov = (covered_stmt / total_stmt) if total_stmt else 0.0
    branch_cov = (covered_branch / total_branch) if total_branch else 0.0
    return {'line_cov': line_cov, 'branch_cov': branch_cov}

def main(path, ks):
    data = read_jsonl(path)
    tmp_prefix = "tmp_covk_"
    # 청소
    for item in os.listdir('.'):
        if item.startswith(tmp_prefix) and os.path.isdir(item):
            shutil.rmtree(item, ignore_errors=True)

    line_covs_at_k = {k: [] for k in ks}
    branch_covs_at_k = {k: [] for k in ks}
    n = len(data)

    for i, row in tqdm(list(enumerate(data)), total=n, desc="Computing cov@k"):
        code = row['code']
        tests = row['generated_tests']
        tmp = f"{tmp_prefix}{i}"
        os.makedirs(tmp, exist_ok=True)
        (Path(tmp)/"under_test.py").write_text(code, encoding="utf-8")

        passed = []
        # 개별 테스트 실행 (통과/실패와 무관하게 '실행 가능' 기준으로 포함)
        for j, t in enumerate(tests):
            fname = f"test_{j}.py"
            full = "from under_test import Solution\n" + t
            (Path(tmp)/fname).write_text(full, encoding="utf-8")
            res = run_pytest([fname], cwd=tmp, timeout=60)
            if res.returncode in (0,1):
                passed.append(fname)

        if passed:
            cwd0 = os.getcwd()
            os.chdir(tmp)
            for k in ks:
                cov = coverage_at_k_sample(passed, k, timeout=60)
                line_covs_at_k[k].append(cov['line_cov'])
                branch_covs_at_k[k].append(cov['branch_cov'])
            os.chdir(cwd0)

        shutil.rmtree(tmp, ignore_errors=True)

    # 평균 출력 (문제 수로 나눔: 테스트 수 부족 문제는 0으로 반영)
    print("\n--- cov@k 결과 (평균) ---")
    for k in ks:
        avg_l = sum(line_covs_at_k[k]) / n if n else 0.0
        avg_b = sum(branch_covs_at_k[k]) / n if n else 0.0
        print(f"line coverage@{k} {avg_l}")
        print(f"branch coverage@{k} {avg_b}")

if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--path", type=str, required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[1,2,5])
    args = ap.parse_args()
    main(args.path, args.ks)