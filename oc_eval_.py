# eval_single_mp_robust_log.py
import os, sys, subprocess, json, shutil, random, multiprocessing as mp
from pathlib import Path
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from tqdm import tqdm
import logging

# --------------------------- logging helpers ---------------------------
def setup_root_logger(level: str = "INFO", logfile: str = None):
    lvl = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger()
    logger.setLevel(lvl)
    # 기존 핸들러 제거
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if logfile:
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger

def make_problem_logger(index: int, pid: int, work_dir: Path, level: int = logging.DEBUG):
    logger = logging.getLogger(f"prob.{index}.{pid}")
    logger.setLevel(level)
    # 파일 핸들러 (문제별)
    fh = logging.FileHandler(work_dir / "debug.log", encoding="utf-8")
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%H:%M:%S")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger

def close_logger_handlers(logger: logging.Logger):
    for h in list(logger.handlers):
        try:
            h.flush()
            h.close()
        except Exception:
            pass
        logger.removeHandler(h)

# --------------------------- subprocess helpers ---------------------------
def _coerce_str(x):
    if x is None:
        return ""
    if isinstance(x, bytes):
        try:
            return x.decode("utf-8", "replace")
        except Exception:
            return x.decode("latin-1", "replace")
    return str(x)

def run_pytest(cmd_args, cwd=None, timeout=60, autoload=True, logger: logging.Logger = None):
    """
    pytest 실행. autoload=False면 외부 플러그인 자동 로딩 OFF.
    """
    env = os.environ.copy()
    if not autoload:
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    else:
        env.pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD", None)

    base = [sys.executable, "-m", "pytest", "-q", "--maxfail=1", "--disable-warnings", "--cache-clear"]
    cmd = base + list(cmd_args)
    if logger:
        logger.debug(f"[run_pytest] cwd={cwd}\n  cmd={' '.join(cmd)}\n  autoload={autoload}")
    try:
        res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, timeout=timeout, env=env)
        if logger:
            logger.debug(f"[run_pytest] rc={res.returncode}\n  stdout={res.stdout[-400:]}\n  stderr={res.stderr[-400:]}")
        return res
    except subprocess.TimeoutExpired as e:
        if logger:
            logger.warning(f"[run_pytest] TIMEOUT {timeout}s")
        return subprocess.CompletedProcess(cmd, 124, _coerce_str(e.stdout), _coerce_str(e.stderr)+f"\n[TIMEOUT {timeout}s]")

def run_cmd(cmd, cwd=None, timeout=60, env=None, logger: logging.Logger = None, tag: str = "run_cmd"):
    if logger:
        env_dbg = {} if not env else {k: env[k] for k in ["PYTHONPATH","COVERAGE_FILE"] if k in env}
        logger.debug(f"[{tag}] cwd={cwd}\n  cmd={' '.join(cmd)}\n  env_part={env_dbg}")
    try:
        res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, timeout=timeout, env=env)
        if logger:
            logger.debug(f"[{tag}] rc={res.returncode}\n  stdout={res.stdout[-400:]}\n  stderr={res.stderr[-400:]}")
        return res
    except subprocess.TimeoutExpired as e:
        if logger:
            logger.warning(f"[{tag}] TIMEOUT {timeout}s")
        return subprocess.CompletedProcess(cmd, 124, _coerce_str(e.stdout), _coerce_str(e.stderr)+f"\n[TIMEOUT {timeout}s]")

# --------------------------- data utils ---------------------------
def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

# --------------------------- coverage helpers ---------------------------
def coverage_at_k_sample(passed_tests_paths, k, work_dir, seed, timeout=60, logger: logging.Logger = None):
    """
    통과한 테스트 중 k개를 샘플링하여 coverage.json 생성 후 커버리지 계산.
    1) pytest-cov 시도 (autoload 켬) → 실패 시
    2) coverage.py CLI로 폴백
    """
    if logger:
        logger.debug(f"[cov@{k}] start | passed_tests={len(passed_tests_paths)} | seed={seed}")
    if not passed_tests_paths:
        return {'line_cov': 0.0, 'branch_cov': 0.0, 'stderr': ""}

    rnd = random.Random(seed)
    sample = passed_tests_paths[:]
    rnd.shuffle(sample)
    test_group = sample[:k]

    cov_json = Path(work_dir) / "coverage.json"
    if cov_json.exists():
        try:
            cov_json.unlink()
            if logger:
                logger.debug(f"[cov@{k}] removed old coverage.json")
        except OSError:
            if logger:
                logger.warning(f"[cov@{k}] failed to remove old coverage.json")

    # --- Try A: pytest-cov ---
    resA = run_pytest(
        ["-p", "pytest_cov", "--cov=under_test", "--cov-branch", "--cov-report=json:coverage.json"] + test_group,
        cwd=work_dir, timeout=timeout, autoload=True, logger=logger
    )
    if cov_json.exists() and resA.returncode in (0, 1):
        if logger:
            logger.info(f"[cov@{k}] pytest-cov success | rc={resA.returncode} | coverage.json exists")
        return _parse_cov_json(cov_json, resA.stderr, logger=logger, tag=f"cov@{k}/pytest-cov")

    if logger:
        logger.info(f"[cov@{k}] pytest-cov path failed or coverage.json missing; fallback to coverage CLI")

    # --- Try B: coverage.py CLI fallback ---
    env = os.environ.copy()
    env.pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD", None)
    env["PYTHONPATH"] = str(work_dir) + (os.pathsep + env["PYTHONPATH"] if "PYTHONPATH" in env else "")
    env["COVERAGE_FILE"] = str(Path(work_dir) / ".coverage")

    # 1) coverage run -m pytest ...
    resB1 = run_cmd([sys.executable, "-m", "coverage", "run", "--branch",
                     "--source=under_test", "-m", "pytest", "-q", "--maxfail=1",
                     "--disable-warnings", "--cache-clear"] + test_group,
                    cwd=work_dir, timeout=timeout, env=env, logger=logger, tag=f"cov@{k}/coverage-run")
    # 2) coverage json -o coverage.json
    resB2 = run_cmd([sys.executable, "-m", "coverage", "json", "-o", "coverage.json"],
                    cwd=work_dir, timeout=timeout, env=env, logger=logger, tag=f"cov@{k}/coverage-json")

    if (resB1.returncode in (0,1)) and (resB2.returncode == 0) and cov_json.exists():
        if logger:
            logger.info(f"[cov@{k}] coverage CLI success | rc1={resB1.returncode}, rc2={resB2.returncode}")
        return _parse_cov_json(cov_json, resA.stderr + "\n" + resB1.stderr + "\n" + resB2.stderr,
                               logger=logger, tag=f"cov@{k}/coverage-cli")

    # 실패 시 0 반환, stderr 동봉
    if logger:
        logger.error(f"[cov@{k}] coverage failed; coverage.json exists? {cov_json.exists()}")
    return {'line_cov': 0.0, 'branch_cov': 0.0,
            'stderr': (resA.stderr or "") + "\n" + (resB1.stderr or "") + "\n" + (resB2.stderr or "")}

def _parse_cov_json(cov_json: Path, stderr: str, logger: logging.Logger = None, tag: str = "coverage-parse"):
    try:
        cov_report = json.loads(cov_json.read_text(encoding="utf-8"))
    except Exception as e:
        if logger:
            logger.exception(f"[{tag}] parse error: {e}")
        return {'line_cov': 0.0, 'branch_cov': 0.0, 'stderr': f"{stderr}\n[parse error] {e}"}

    totals = cov_report.get('totals', {})
    total_stmt     = totals.get('num_statements', totals.get('statements', 0))
    covered_stmt   = totals.get('covered_lines', totals.get('covered_statements', 0))
    total_branch   = totals.get('num_branches', totals.get('branches', 0))
    covered_branch = totals.get('covered_branches', 0)

    line_cov = (covered_stmt / total_stmt) if total_stmt else 0.0
    branch_cov = (covered_branch / total_branch) if total_branch else 0.0

    if logger:
        files_keys = list((cov_report.get("files") or {}).keys())
        logger.debug(f"[{tag}] totals: stmts={total_stmt}, covered={covered_stmt}, "
                     f"branches={total_branch}, covered_br={covered_branch}, files={len(files_keys)}")
        if not total_stmt:
            logger.warning(f"[{tag}] totals.num_statements == 0 (files head: {files_keys[:3]})")

    return {'line_cov': line_cov, 'branch_cov': branch_cov, 'stderr': stderr}

# --------------------------- worker ---------------------------
def process_one_problem(args):
    index, data, ks, base_timeout, keep_tmp = args
    code = data['code']
    generated_tests = data['generated_tests']

    pid = os.getpid()
    temp_dir = Path(f"tmp_analysis_{index}_{pid}")
    prob_logger = None
    stderr_buf = []

    try:
        temp_dir.mkdir(parents=True, exist_ok=True)
        prob_logger = make_problem_logger(index, pid, temp_dir, level=logging.DEBUG)
        prob_logger.info(f"[problem {index}] start | pid={pid} | tests={len(generated_tests)}")

        (temp_dir / "under_test.py").write_text(code, encoding="utf-8")
        prob_logger.debug("[write] under_test.py saved")

        total_generated = len(generated_tests)
        syn_ok = 0
        exec_ok = 0
        passed_tests = []

        # 개별 테스트 실행
        for j, test_case in enumerate(generated_tests):
            try:
                compile(test_case, "<string>", "exec")
                syn_ok += 1
            except (SyntaxError, ValueError) as e:
                prob_logger.debug(f"[test {j}] SYNTAX ERROR: {e}")
                continue

            test_filename = f"test_{j}.py"
            full_test_code = "from under_test import Solution\n" + test_case
            (temp_dir / test_filename).write_text(full_test_code, encoding="utf-8")

            res = run_pytest([test_filename], cwd=temp_dir, timeout=base_timeout, autoload=False, logger=prob_logger)
            if res.returncode in (0, 1):
                exec_ok += 1
            if res.returncode == 0:
                passed_tests.append(test_filename)
                prob_logger.debug(f"[test {j}] PASS")
            elif res.returncode == 1:
                prob_logger.debug(f"[test {j}] FAIL")
            elif res.returncode == 124:
                prob_logger.debug(f"[test {j}] TIMEOUT")
            else:
                prob_logger.debug(f"[test {j}] rc={res.returncode}")

        prob_logger.info(f"[problem {index}] syn_ok={syn_ok}, exec_ok={exec_ok}, pass_tests={len(passed_tests)}")

        avg_line = None
        avg_branch = None
        k_line = {k: None for k in ks}
        k_branch = {k: None for k in ks}

        if passed_tests:
            seed_base = 1234567 + index * 17

            # 전체 평균
            rc = coverage_at_k_sample(passed_tests, len(passed_tests), temp_dir, seed=seed_base,
                                      timeout=base_timeout, logger=prob_logger)
            stderr_buf.append(rc.get('stderr', ''))
            avg_line = rc['line_cov']; avg_branch = rc['branch_cov']
            prob_logger.info(f"[problem {index}] avg_cov: line={avg_line:.4f}, branch={avg_branch:.4f}")

            # k별
            for k in ks:
                rk = coverage_at_k_sample(passed_tests, k, temp_dir, seed=seed_base + k*37,
                                          timeout=base_timeout, logger=prob_logger)
                stderr_buf.append(rk.get('stderr', ''))
                k_line[k] = rk['line_cov']; k_branch[k] = rk['branch_cov']
                prob_logger.info(f"[problem {index}] cov@{k}: line={k_line[k]:.4f}, branch={k_branch[k]:.4f}")
        else:
            prob_logger.warning(f"[problem {index}] no passing tests -> coverage skipped")

        return {
            'generated': total_generated,
            'syn_ok': syn_ok,
            'exec_ok': exec_ok,
            'avg_line': avg_line,
            'avg_branch': avg_branch,
            'k_line': k_line,
            'k_branch': k_branch,
            'stderr': "\n".join(filter(None, stderr_buf))[:4000],
            'work_dir': str(temp_dir),
        }
    finally:
        if prob_logger:
            close_logger_handlers(prob_logger)
        if not keep_tmp:
            shutil.rmtree(temp_dir, ignore_errors=True)

# --------------------------- aggregator ---------------------------
def analyze_results_mp(generated_data, ks, workers, timeout, keep_tmp):
    total_problems = len(generated_data)
    logging.info(f"[main] problems={total_problems}, workers={workers}, timeout={timeout}, keep_tmp={keep_tmp}")

    total_generated = 0
    syn_ok_total = 0
    exec_ok_total = 0

    k_lines = {k: [] for k in ks}
    k_branches = {k: [] for k in ks}
    all_line = []
    all_branch = []

    first_cov_warn = None
    args_iter = [(i, generated_data[i], ks, timeout, keep_tmp) for i in range(total_problems)]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(process_one_problem, a) for a in args_iter]
        for fut in tqdm(as_completed(futures), total=total_problems, desc="Analyzing (mp)"):
            res = fut.result()
            total_generated += res['generated']
            syn_ok_total += res['syn_ok']
            exec_ok_total += res['exec_ok']

            if res['avg_line'] is not None:
                all_line.append(res['avg_line'])
            if res['avg_branch'] is not None:
                all_branch.append(res['avg_branch'])

            for k in ks:
                if res['k_line'].get(k) is not None:
                    k_lines[k].append(res['k_line'][k])
                if res['k_branch'].get(k) is not None:
                    k_branches[k].append(res['k_branch'][k])

            if not first_cov_warn and res.get('stderr'):
                msg = res['stderr']
                if ("pytest_cov" in msg and "could not be loaded" in msg) or \
                   ("No module named 'pytest_cov'" in msg) or \
                   ("No module named coverage" in msg) or \
                   ("totals.num_statements == 0" in msg):
                    first_cov_warn = msg

    print("\n--- 분석 결과 (multiprocess) ---")
    syn_correct = (syn_ok_total / total_generated) if total_generated else 0.0
    exec_correct = (exec_ok_total / total_generated) if total_generated else 0.0
    print(f"Syntax Correctness: {syn_correct}")
    print(f"Executable Correctness: {exec_correct}")

    for k in ks:
        vals_l = k_lines[k]; vals_b = k_branches[k]
        avg_line_cov_k = (sum(vals_l) / len(vals_l)) if vals_l else 0.0
        avg_branch_cov_k = (sum(vals_b) / len(vals_b)) if vals_b else 0.0
        print(f"line coverage@{k} {avg_line_cov_k}")
        print(f"branch coverage@{k} {avg_branch_cov_k}")

    avg_line_cov = (sum(all_line) / len(all_line)) if all_line else 0.0
    avg_branch_cov = (sum(all_branch) / len(all_branch)) if all_branch else 0.0
    print(f"Average Line Coverage: {avg_line_cov}, Average Branch Coverage: {avg_branch_cov}")

    if first_cov_warn:
        print("\n[경고] 커버리지 측정 경로에서 오류 힌트:")
        print(first_cov_warn[:2000])

# --------------------------- main ---------------------------
def main():
    parser = ArgumentParser()
    parser.add_argument("--path", type=str,
                        default="orchestrator_results/intelligent_tests_CodeQwen1.5-7B-Chat.jsonl")
    parser.add_argument("--ks", type=int, nargs="+", default=[1,2,5])
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count()//2))
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--loglevel", type=str, default="INFO", choices=["DEBUG","INFO","WARNING","ERROR"])
    parser.add_argument("--logfile", type=str, default=None)
    parser.add_argument("--keep-tmp", action="store_true", help="임시 폴더 보존 (디버깅용)")
    args = parser.parse_args()

    setup_root_logger(args.loglevel, args.logfile)

    if not os.path.exists(args.path):
        logging.error(f"오류: 파일 '{args.path}'를 찾을 수 없습니다.")
        return

    logging.info(f"[main] analyzing file: {args.path}")
    data = read_jsonl(args.path)
    analyze_results_mp(data, ks=args.ks, workers=max(1, args.workers), timeout=args.timeout, keep_tmp=args.keep_tmp)

if __name__ == "__main__":
    main()