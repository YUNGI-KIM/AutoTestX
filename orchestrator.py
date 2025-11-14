# orchestrator.py — resume 지원 + 커버리지 폴백 안정화 + kept-no-worse 정책 + 예외 무중단 실행
import os
import sys
import re
import ast
import csv
import json
import bisect
import shutil
import random
import subprocess
import tempfile
import time
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from datetime import datetime

# --- 사용자 유틸 ---
from data_utils import read_jsonl, write_jsonl
from format_ import reformat_case_byrules, remove_extra

# ===================== 모델 / 템플릿 유틸 =====================

MODELS_NO_SYS = [
    "google/gemma-1.1-7b-it",
    "bigcode/starcoder2-15b-instruct-v0.1",
    "mistralai/Mistral-7B-Instruct-v0.3",
]

def _use_no_sys(model_id: str) -> bool:
    mids = [m.lower() for m in MODELS_NO_SYS]
    mid = model_id.lower()
    return any(mid == m or mid.startswith(m.rsplit("-", 1)[0]) for m in mids)

def _apply_chat_template_safe(generator, messages: List[Dict[str, str]]):
    try:
        return generator.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        flat = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            flat.append(f"{role.upper()}: {content}")
        return "\n\n".join(flat) + "\n\nASSISTANT:"

# ===================== 전역 도구 =====================

def append_jsonl_one(record: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def set_global_seed(seed: int = 42):
    random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        np.random.seed(seed)
    except Exception:
        pass

# ===================== 예외/로깅 유틸 =====================

class KeepRunningError(Exception):
    """예상 가능한 오류를 상위로 전파하되 프로그램 중단 없이 계속 진행하기 위한 내부 예외"""
    pass

def log_exception(logger, where: str, e: Exception):
    msg = f"[EXC] {where}: {type(e).__name__}: {e}"
    if logger: logger.log("ERROR", msg)
    else: print(msg)

# ===================== 코드 정제 · 검사 =====================

ASSERT_GUIDELINES = """
TEST WRITING GUIDELINES (VERY IMPORTANT):
- Do NOT hardcode expected answers. Compute dynamically.
- For floating-point comparisons use: assert abs(got - expected) < 1e-9
- Include at least one edge case.
- Output only one pytest-style test function starting with 'def test_...'.
- You may call the target multiple times inside one test to cover both outcomes.
""".strip()

def _is_valid_python(src: str) -> bool:
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False

def _strip_markdown_fences(raw_text: str) -> str:
    """Strips ```python ... ``` or ``` ... ``` fences from raw LLM output."""
    pattern = r"```(?:python)?\s*\n(.*?)\n```"
    match = re.search(pattern, raw_text, re.DOTALL | re.MULTILINE)
    if match:
        return match.group(1).strip()

    # Fallback: try to extract code-looking lines
    lines = raw_text.splitlines()
    code_lines = []
    in_code = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("def test") or stripped.startswith("assert "):
            in_code = True
        if in_code and stripped and not stripped.startswith("#"):
            code_lines.append(line)
        elif in_code and not stripped:
            code_lines.append(line)
    if code_lines:
        return "\n".join(code_lines).strip()

    return raw_text.strip()

def soften_float_asserts(txt, eps=1e-9):
    # RHS가 숫자 리터럴인 동치 단정을 abs 비교로 치환
    lhs=r"[A-Za-z_][A-Za-z0-9_().+\-/*\s]*"
    num=r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    pat=rf"(?m)^\s*assert\s+\(?\s*({lhs})\s*\)?\s*==\s*({num})\s*$"
    return re.sub(pat, rf"assert abs(\1 - \2) < {eps}", txt)

# ===================== AST branch analyzer =====================

def analyze_branches(src: str) -> Dict[int, str]:
    try:
        t = ast.parse(src)
    except SyntaxError as e:
        print(f"CRITICAL: Failed to parse source code for branch analysis: {e}")
        print("Source snapshot:\n", src[:1000])
        return {}
    br: Dict[int, str] = {}
    for n in ast.walk(t):
        if isinstance(n, ast.If):
            br[n.lineno] = ast.unparse(n.test).strip()
        elif isinstance(n, ast.While):
            br[n.lineno] = ast.unparse(n.test).strip()
        elif isinstance(n, ast.For):
            br[n.lineno] = "loop"
    return br

def nearest_branch_line(keys: List[int], line: int) -> Optional[int]:
    if not keys:
        return None
    pos = bisect.bisect_left(keys, line)
    cand = []
    if pos > 0:
        cand.append(keys[pos - 1])
    if pos < len(keys):
        cand.append(keys[pos])
    return min(cand, key=lambda k: abs(k - line)) if cand else None

def _excerpt(src: str, line: int, radius: int = 2) -> str:
    lines = src.splitlines()
    i0 = max(0, line - 1 - radius)
    i1 = min(len(lines), line - 1 + radius + 1)
    return "\n".join(f"{i+1:>4}: {lines[i]}" for i in range(i0, i1))

# ===================== Run Logger =====================

class RunLogger:
    def __init__(self, base_out_dir: Path, log_level: str = "INFO", keep_tmp: bool = False):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = base_out_dir / f"run_{ts}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.keep_tmp = keep_tmp
        self.log_path = self.run_dir / "run.log"
        self.jsonl_path = self.run_dir / "iterations.jsonl"
        self.csv_path = self.run_dir / "metrics.csv"
        self.problem_results_path = self.run_dir / "problem_results.jsonl"

        self.level = {"DEBUG":10,"INFO":20,"WARN":30,"ERROR":40}.get(log_level.upper(),20)

        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "func_name","iter","accepted","branch_cov","line_cov","loss",
                    "target_line","target_cond","num_missing_branches","num_missing_lines",
                    "num_tests_in_suite","note"
                ])

    def log(self, lvl: str, msg: str):
        if {"DEBUG":10,"INFO":20,"WARN":30,"ERROR":40}.get(lvl,20) < self.level:
            return
        line = f"[{datetime.now().strftime('%H:%M:%S')}][{lvl}] {msg}\n"
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line)
        print(line, end="")

    def log_jsonl(self, obj: dict):
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def log_csv(self, row: list):
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

    def log_problem_result(self, obj: dict):
        with open(self.problem_results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def artefact_dir(self, iter_idx: int) -> Path:
        p = self.run_dir / "artefacts" / f"iter_{iter_idx:02d}"
        p.mkdir(parents=True, exist_ok=True)
        return p

# ===================== 프리앰블 생성기 =====================

def generate_universal_line_fuzz_preamble(fn):
    return f'''
import itertools, inspect, random
random.seed(1337)

def test_{fn}_universal_line_fuzz():
    try:
        from under_test import {fn} as F
    except Exception:
        from under_test import Solution
        F = getattr(Solution(), '{fn}')

    sig = inspect.signature(F)
    params = [p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    arity = len(params)

    scalars = [0,1,-1,2,-2,10,-10, 0.0, -0.0, 1.5, -2.5, float("inf"), float("-inf")]
    strings = ["", "a", "ab", "abc", "   ", "한글", "á", "*", "?", "*?","a*"]
    lists = [[], [0], [1,1,1], [1,2,3], [3,2,1], [-1,0,2,-3]]
    maps = [ {{}}, {{'a':1}}, {{'x':0,'y':2}} ]
    sets_ = [ set(), {{1,2,3}} ]
    domain = scalars + strings + lists + maps + sets_ + [None, True, False]

    def call(*args):
        try:
            F(*args)
        except Exception:
            pass

    if arity == 0:
        call()
    elif arity == 1:
        for a in domain:
            call(a)
    elif arity == 2:
        import itertools as _it
        for a,b in _it.islice(_it.product(domain, domain), 0, 400):
            call(a,b)
    else:
        for _ in range(400):
            args = [random.choice(domain) for __ in range(min(arity, 4))]
            call(*args)
'''.strip()

def generate_branch_fuzz_preamble(fn):
    return f'''
import inspect, itertools, random
random.seed(1337)

def test_{fn}_branch_fuzz():
    try:
        from under_test import {fn} as F
    except Exception:
        from under_test import Solution
        F = getattr(Solution(), '{fn}')

    nums   = [-2, -1, 0, 1, 2, 10, -10, 1e-9, -1e-9]
    strs   = ["", "a", "A", "aa", "abc", "   ", " a", "a ", "Aa", "á", "한글"]
    seqs   = [[], [0], [1,1,1], [1,2,3], [3,2,1], [-1,0,2,-3]]
    sets_  = [set(), {{1}}, {{1,2}}, {{2,3}}]
    maps   = [{{}}, {{'a':1}}, {{'x':0,'y':2}}]
    bools  = [False, True]
    none_  = [None]
    base   = nums + strs + seqs + list(sets_) + maps + bools + none_

    def call(*args):
        try:
            F(*args)
        except Exception:
            pass

    sig = inspect.signature(F)
    params = [p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    arity = len(params)

    if arity == 1:
        for x in nums:
            call(x); call(x+1); call(x-1)
        for s in strs:
            call(s); call(s.strip()); call(s.lower()); call(s.upper()); call(s+s)
        for a in seqs:
            call(a); call(list(reversed(a)))
            if len(a)>0: call(a + [a[0]])
        for v in list(sets_) + maps + bools + none_:
            call(v)
    elif arity == 2:
        for a in nums:
            for b in (a-1, a, a+1):
                call(a, b)
        for a in strs:
            for b in [a, a.strip(), a+a, a.lower(), a.upper()]:
                call(a, b)
        for a in seqs:
            call(a, a); call(a, list(reversed(a)))
            if len(a)>0: call(a, a + [a[0]])
        mixA = [0, [], "", {{}}, set(), True, False, None]
        mixB = [1, [1], "x", {{"k":1}}, {{1}}, False, True, None]
        for a,b in zip(mixA, mixB):
            call(a,b); call(b,a)
    else:
        dom = base
        for _ in range(600):
            args = []
            for __ in range(min(arity, 4)):
                x = random.choice(dom)
                if isinstance(x, str) and random.random() < 0.4:
                    x = x.strip() if random.random()<0.5 else x*2
                if isinstance(x, list) and random.random() < 0.4:
                    x = list(reversed(x)) if random.random()<0.5 else (x + ([x[0]] if x else []))
                args.append(x)
            call(*args)
'''.strip()

def generate_mr_preamble(fn):
    return f'''
import random, itertools
random.seed(1337)

def test_{fn}_metamorphic():
    try:
        from under_test import {fn} as F
    except Exception:
        from under_test import Solution
        F = getattr(Solution(), '{fn}')

    def _safe_len(x):
        try: return len(x)
        except Exception: return None

    def _iterable(x):
        try:
            iter(x); 
            return not isinstance(x, (str, bytes))
        except Exception:
            return False

    def _as_bag(x):
        try:
            return tuple(sorted(x))
        except Exception:
            try:
                return tuple(sorted(list(x)))
            except Exception:
                try:
                    return tuple(sorted(map(str, x)))
                except Exception:
                    return None

    def _call(v):
        try: return F(v)
        except Exception: return object()

    nums = [[], [0], [1,2,3], [3,2,1], [-1,0,2,-3],
            [i for i in range(5)], [i for i in range(20)]]
    strs = ["", "a", "A", "aa", "abc", "   ", " a", "a ", "Aa", "á", "한글"]
    sets_ = [set(), {{1}}, {{1,2}}, {{2,3}}]
    maps  = [{{}}, {{'a':1}}, {{'x':0,'y':2}}]

    # permutation/reversal invariants (soft guards)
    for base in nums:
        x = list(base); y = list(base); random.shuffle(y); xr = list(reversed(x))
        rx, ry, rr = _call(x), _call(y), _call(xr)
        lx, ly, lr = _safe_len(rx), _safe_len(ry), _safe_len(rr)
        if lx is not None and ly is not None: assert lx == ly
        if lx is not None and lr is not None: assert lx == lr
        if _iterable(rx) and _iterable(ry):
            bx, by = _as_bag(rx), _as_bag(ry)
            if bx is not None and by is not None: assert bx == by

    for s in strs:
        _ = (_call(s), _call(s.strip()), _call(s.lower()), _call(s.upper()), _call(s+s))

    for s in sets_:
        _ = (_call(s), _call(set(s)))
    for d in maps:
        r0 = _call(d)
        d2 = dict(reversed(list(d.items()))) if d else d
        r1 = _call(d2)
'''.strip()

# ===================== Agents =====================

class AnalystAgent:
    def analyze(self, source_code: str):
        tree = ast.parse(source_code)
        branches = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.For, ast.While)):
                condition = None
                if hasattr(node, 'test') and node.test is not None:
                    try:
                        condition = ast.unparse(node.test).strip()
                    except Exception:
                        condition = "loop_or_condition"
                else:
                    condition = "loop"
                branches[node.lineno] = condition
        return {"full_code": source_code, "branch_locations": branches}

    def get_condition_at_line(self, analysis_report, line_number):
        return analysis_report["branch_locations"].get(line_number)

class StrategistAgent:
    def __init__(self, base_prompt_template: str, analyst: AnalystAgent, max_failures_per_branch: int = 2):
        self.base_prompt_template = base_prompt_template
        self.analyst = analyst
        self.max_failures_per_branch = max_failures_per_branch
        self.branch_failure_count: Dict[int, int] = {}

    def reset(self):
        self.branch_failure_count.clear()

    def create_prompt(self, program_data: dict, analysis_report: dict, coverage_details: dict = None):
        base_prompt = self.base_prompt_template.format(
            lang='python',
            program=program_data['python_solution'],
            description=program_data.get('description', ''),
            func_name=program_data['func_name']
        ) + "\n\n" + ASSERT_GUIDELINES

        strict_suffix = (
            "\n\nREQUIREMENTS:\n"
            "- Output ONLY one pytest-style function starting with 'def test_...'\n"
            "- No explanations, comments, or extra text\n"
            "- Avoid duplicates with previously generated tests\n"
        )

        if coverage_details and coverage_details.get("missing_branches"):
            missing_branches = set(coverage_details["missing_branches"])
            target_branch = None
            for branch_line in sorted(missing_branches):
                failures = self.branch_failure_count.get(branch_line, 0)
                if failures < self.max_failures_per_branch:
                    target_branch = branch_line
                    break

            if target_branch:
                self.branch_failure_count[target_branch] = self.branch_failure_count.get(target_branch, 0) + 1
                condition = self.analyst.get_condition_at_line(analysis_report, target_branch)
                snippet = _excerpt(program_data['python_solution'], target_branch)
                additional = (
                    f"\n\n[Code excerpt around line {target_branch}]\n{snippet}\n"
                    f"\nIMPORTANT TASK:\n"
                    f"- Generate a test that covers both outcomes of condition `{condition}` at line {target_branch}.\n"
                    f"- You may call the function twice inside one test.\n"
                )
                print(f"[Strategist] Target line {target_branch} (attempt {self.branch_failure_count[target_branch]}/{self.max_failures_per_branch}), cond: {condition}")
                return base_prompt + additional + strict_suffix

        print("[Strategist] No eligible branches or all targets exceeded failure limit. Use base prompt.")
        return base_prompt + strict_suffix

# ===================== Validator =====================

@dataclass
class ValidationResult:
    total_branch_coverage: float
    total_line_coverage: float
    missing_branches: List[int]
    missing_lines: List[int]
    error: str = ""

class ValidatorAgent:
    def __init__(self, timeout_sec: int = 60, keep_tmp: bool = False, logger: Optional[RunLogger] = None):
        self.timeout_sec = timeout_sec
        self.keep_tmp = keep_tmp
        self.logger = logger

    def _compose_header(self, source_code: str, func_name: str) -> str:
        if "class Solution" in source_code:
            return "from under_test import Solution\n"
        return f"from under_test import {func_name}\n"

    def _run_pytest_cov(self, temp_dir: str) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        # 플러그인 자동로드 비활성화 제거
        env.pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD", None)
        
        # 절대 경로 사용
        temp_path = Path(temp_dir).absolute()
        coverage_json = temp_path / "coverage.json"
        
        # pytest-cov 대신 coverage + pytest 조합으로 직접 실행
        # 이 방식이 더 안정적임
        cmd = [
            sys.executable, "-m", "coverage", "run",
            "--branch",
            "--source=under_test",
            "-m", "pytest",
            "--tb=short",
            "-q",
            "--maxfail=1",
            "--disable-warnings",
            "test_generated.py"
        ]
        
        result = subprocess.run(
            cmd,
            cwd=str(temp_path),
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            env=env
        )
        
        # coverage.json 생성
        if result.returncode in [0, 1]:  # 0=성공, 1=테스트 실패지만 coverage는 수집됨
            json_cmd = [
                sys.executable, "-m", "coverage", "json",
                "-o", str(coverage_json)
            ]
            subprocess.run(
                json_cmd,
                cwd=str(temp_path),
                capture_output=True,
                text=True,
                timeout=self.timeout_sec // 2,
                env=env
            )
        
        return result

    def _fallback_coverage(self, temp_dir):
        """이 메서드는 더 이상 필요하지 않지만 호환성을 위해 유지"""
        tmp = Path(temp_dir).absolute()
        tmp.mkdir(parents=True, exist_ok=True)
        
        env = os.environ.copy()
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        
        # Step 1: coverage run
        result1 = subprocess.run(
            [sys.executable, "-m", "coverage", "run",
             "--branch",
             "--source=under_test",
             "-m", "pytest",
             "-q", "--maxfail=1",
             "test_generated.py"],
            cwd=str(tmp),
            capture_output=True,
            text=True,
            timeout=self.timeout_sec * 2,
            env=env,
        )
        
        if self.logger:
            self.logger.log("DEBUG", f"coverage run returncode: {result1.returncode}")
        
        # Step 2: coverage json
        coverage_json_path = tmp / "coverage.json"
        result2 = subprocess.run(
            [sys.executable, "-m", "coverage", "json",
             "-o", str(coverage_json_path)],
            cwd=str(tmp),
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            env=env,
        )
        
        if self.logger:
            self.logger.log("DEBUG", f"coverage json returncode: {result2.returncode}")
            self.logger.log("DEBUG", f"coverage.json exists: {coverage_json_path.exists()}")

    def _parse_coverage_json(self, coverage_json_path: Path) -> Dict[str, Any]:
        data = json.loads(coverage_json_path.read_text(encoding="utf-8"))
        files = data.get("files", {})
        ut = files.get("under_test.py")
        if not ut:
            for k, v in files.items():
                if k.endswith("/under_test.py") or k.endswith("\\under_test.py") or k.endswith("under_test.py"):
                    ut = v
                    break
        if not ut:
            return {"branch": 0.0, "line": 0.0, "missing_lines": [], "missing_branches": []}

        sumry = ut.get("summary", {})
        nb = float(sumry.get("num_branches", 0) or 0)
        cb = float(sumry.get("covered_branches", 0) or 0)
        ns = float(sumry.get("num_statements", 0) or 0)
        cs = float(sumry.get("covered_lines", 0) or 0)

        branch_cov = (cb/nb*100.0) if nb > 0 else 0.0
        line_cov   = (cs/ns*100.0) if ns > 0 else 0.0

        mb_raw = ut.get("missing_branches", []) or []
        missing_branches = []
        for it in mb_raw:
            try:
                missing_branches.append(int(it[0] if isinstance(it,(list,tuple)) else it))
            except Exception:
                pass
        ml_raw = ut.get("missing_lines", []) or []
        missing_lines = sorted({int(x[0] if isinstance(x,(list,tuple)) else x) for x in ml_raw}) if ml_raw else []
        return {
            "branch": branch_cov,
            "line": line_cov,
            "missing_lines": missing_lines,
            "missing_branches": sorted(set(missing_branches))
        }

    def validate_and_measure(self, source_code: str, test_code: str, func_name: str,
                             temp_dir: str = None) -> ValidationResult:
        # 고유 임시 디렉터리 사용
        if temp_dir is None:
            uniq = f"temp_validation_{os.getpid()}_{int(time.time()*1e6)}"
            temp_dir = str(Path.cwd() / uniq)

        tmp = Path(temp_dir).absolute()
        
        # 기존 디렉토리 정리
        if tmp.exists():
            try:
                shutil.rmtree(tmp)
            except Exception as e:
                if self.logger:
                    self.logger.log("WARN", f"Failed to remove existing temp dir: {e}")
        
        # 새로 생성
        tmp.mkdir(parents=True, exist_ok=True)

        if self.logger:
            self.logger.log("DEBUG", f"[TMP] using {tmp}")

        try:
            # 파일 작성
            under_test_path = tmp / "under_test.py"
            test_path = tmp / "test_generated.py"
            
            under_test_path.write_text(source_code, encoding="utf-8")
            header = self._compose_header(source_code, func_name)
            test_path.write_text(header + test_code, encoding="utf-8")
            
            # 파일 존재 확인
            if not under_test_path.exists() or not test_path.exists():
                return ValidationResult(0.0, 0.0, [], [],
                                      error="Failed to create test files")

            # coverage run + json 생성 (개선된 _run_pytest_cov 사용)
            try:
                res = self._run_pytest_cov(str(tmp))
                if self.logger and self.logger.level <= 10:  # DEBUG
                    self.logger.log("DEBUG", f"pytest returncode: {res.returncode}")
                    if res.stderr:
                        self.logger.log("DEBUG", f"pytest stderr: {res.stderr[:300]}")
            except subprocess.TimeoutExpired:
                return ValidationResult(0.0, 0.0, [], [],
                                      error=f"Pytest timed out after {self.timeout_sec}s.")
            except Exception as e:
                if self.logger:
                    self.logger.log("ERROR", f"Pytest execution failed: {e}")
                return ValidationResult(0.0, 0.0, [], [],
                                      error=f"Pytest execution failed: {e}")

            cov_json = tmp / "coverage.json"
            
            # coverage.json 존재 확인
            if not cov_json.exists():
                if self.logger:
                    self.logger.log("WARN", "coverage.json not found after coverage run.")
                    self.logger.log("DEBUG", f"Files in temp dir: {[f.name for f in tmp.iterdir()]}")
                
                # 재시도 1회
                try:
                    if self.logger:
                        self.logger.log("INFO", "Retrying coverage collection...")
                    self._run_pytest_cov(str(tmp))
                except Exception as e:
                    if self.logger:
                        self.logger.log("ERROR", f"Retry failed: {e}")
                
                # 여전히 없으면 에러
                if not cov_json.exists():
                    stderr = res.stderr if 'res' in locals() else ""
                    stdout = res.stdout if 'res' in locals() else ""
                    err = (f"coverage.json not found after retry.\n"
                          f"Temp dir: {tmp}\n"
                          f"Files: {[f.name for f in tmp.iterdir() if tmp.exists()]}\n"
                          f"STDERR: {stderr[:500]}\nSTDOUT: {stdout[:500]}\n")
                    return ValidationResult(0.0, 0.0, [], [], error=err)

            # coverage.json 파싱
            try:
                parsed = self._parse_coverage_json(cov_json)
            except Exception as e:
                if self.logger:
                    self.logger.log("ERROR", f"Failed to parse coverage.json: {e}")
                return ValidationResult(0.0, 0.0, [], [],
                                      error=f"Failed to parse coverage.json: {e}")
            
            return ValidationResult(
                total_branch_coverage=parsed["branch"],
                total_line_coverage=parsed["line"],
                missing_branches=parsed["missing_branches"],
                missing_lines=parsed["missing_lines"],
            )
        finally:
            if not self.keep_tmp and tmp.exists():
                try:
                    shutil.rmtree(tmp)
                except Exception as e:
                    if self.logger:
                        self.logger.log("WARN", f"Failed to cleanup temp dir: {e}")

# ===================== LLM 호출 =====================

def testgeneration_multirround(args, prompt: str, system_message: str, generator):
    template_append = (
        "Generate another test method for the function under test. "
        "Your answer must be different and cover different branches. "
        "Return ONLY one valid pytest-style test starting with 'def test_'. No explanation."
    )

    generated_tests = []
    model_name = getattr(args, 'model', '')
    if _use_no_sys(model_name):
        messages = [{"role": "user", "content": system_message + prompt}]
    else:
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
        ]

    def _one_call(hist):
        chat_prompt = _apply_chat_template_safe(generator, hist)
        return generator(
            chat_prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=0.9,
            repetition_penalty=1.12,
            do_sample=True,
            return_full_text=False,
        )[0]['generated_text']

    for _ in range(args.num_tests):
        try:
            gen = _one_call(messages)
        except RuntimeError as re:
            # CUDA OOM 1회 재시도
            if "out of memory" in str(re).lower():
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                try:
                    chat_prompt = _apply_chat_template_safe(generator, messages)
                    gen = generator(
                        chat_prompt,
                        max_new_tokens=max(256, args.max_tokens // 2),
                        temperature=min(0.2, args.temperature),
                        top_p=0.9,
                        repetition_penalty=1.12,
                        do_sample=True,
                        return_full_text=False,
                    )[0]['generated_text']
                except Exception:
                    gen = "def test_noop():\n    assert True\n"
            else:
                gen = "def test_noop():\n    assert True\n"
        except Exception:
            gen = "def test_noop():\n    assert True\n"

        messages.append({"role": "assistant", "content": gen})
        messages.append({"role": "user", "content": template_append})
        generated_tests.append(gen)
    return generated_tests

# ===================== 오케스트레이션 =====================

def run_intelligent_test_generation(program_data: dict,
                                    args,
                                    generator_pipeline,
                                    strategist: StrategistAgent,
                                    target_coverage: float = 85.0,
                                    max_iterations: int = 20,
                                    extra_attempts_limit: int = 5,
                                    iter_log_path: Path = None,
                                    logger: Optional[RunLogger] = None) -> Dict[str, Any]:
    source_code = program_data['python_solution']
    func_name = program_data['func_name']
    task_num = program_data.get('task_num', -1)

    def _early_exit_ok(stall, args_):
        return getattr(args_, "patience", 0) > 0 and stall >= args_.patience

    analyst = AnalystAgent()
    validator = ValidatorAgent(timeout_sec=getattr(args, "timeout", 60),
                               keep_tmp=getattr(args, "keep_tmp", False),
                               logger=logger)
    strategist.reset()

    # 분석
    br_map = analyze_branches(source_code)
    if logger: logger.log("INFO", f"[분석] 분기 {len(br_map)}개: {br_map}")
    else: print(f"분석 완료: {len(br_map)}개 브랜치 발견")

    current_branch_cov = 0.0  # percent
    current_line_cov = 0.0    # percent
    coverage_details: Dict[str, Any] = None
    generated_tests: List[str] = []

    # 프리앰블 주입 (사용자가 명시적으로 켠 경우)
    if getattr(args, "line_fuzz", False):
        generated_tests.append(generate_universal_line_fuzz_preamble(func_name))
    if getattr(args, "mr", False):
        generated_tests.append(generate_mr_preamble(func_name))
    if getattr(args, "branch_fuzz", False):
        generated_tests.append(generate_branch_fuzz_preamble(func_name))

    extra_attempts = 0
    stall_consec = 0
    LINE_EPS = 1e-3
    BR_EPS = getattr(args, "stagnation_eps", 1e-6)

    # 최선(best) 스냅샷
    best_suite = "\n\n".join(generated_tests) if generated_tests else ""
    best_b, best_l = 0.0, 0.0  # percent 기준

    # 0% 커버리지 문제용 자동 폴백(유니버설/브랜치 퍼즈 자동 주입) 플래그
    auto_fuzz_injected = False

    for i in range(max_iterations):
        if logger: logger.log("INFO", f"--- [시도 {i+1}/{max_iterations}] ---")
        try:
            # 모든 브랜치 이미 커버된 경우 조기 종료
            all_br_covered = bool(coverage_details) and not coverage_details.get("missing_branches")
            if i > 0 and all_br_covered:
                if logger: logger.log("INFO", "모든 브랜치 커버 달성 → 종료")
                break

            # 목표 커버리지는 넘었지만 아직 미해결 브랜치가 남아 있는 경우 → 제한된 추가 시도
            if i > 0 and current_branch_cov >= target_coverage and not all_br_covered:
                extra_attempts += 1
                if logger: logger.log("INFO", f"목표 달성이나 미해결 브랜치 존재. 추가 시도 {extra_attempts}/{extra_attempts_limit}")
                if extra_attempts >= extra_attempts_limit:
                    if logger: logger.log("INFO", "추가 시도 한도 도달. 종료.")
                    break

            # 0% 커버리지 문제에 대한 자동 퍼즈 프리앰블 주입 (3회 이상 정체 + 여전히 0%)
            if (not auto_fuzz_injected
                and i >= 2
                and current_branch_cov < 1e-3
                and current_line_cov < 1e-3):
                if logger: logger.log("INFO", "[AUTO-FUZZ] 0% 커버리지 지속 → line_fuzz + branch_fuzz 자동 주입")
                generated_tests.append(generate_universal_line_fuzz_preamble(func_name))
                generated_tests.append(generate_branch_fuzz_preamble(func_name))
                auto_fuzz_injected = True
                # best_suite도 갱신 (퍼즈 테스트 추가된 상태로 기준 재설정)
                best_suite = "\n\n".join(generated_tests)

            # 프롬프트 생성
            prompt = strategist.create_prompt(program_data, {"branch_locations": br_map}, coverage_details)
            args.num_tests = 1
            new_tests = testgeneration_multirround(args, prompt, system_message, generator_pipeline)
            if not new_tests:
                if logger: logger.log("WARN", "생성 실패. 다음 시도.")
                continue
            raw = new_tests[0]

            # 코드 정제 및 래핑
            body = remove_extra(_strip_markdown_fences(raw), func_name)
            test_name = f'test_{func_name}_{i}'
            if not body.strip().startswith("def test"):
                indented = "\n    ".join(body.strip().splitlines())
                final_test = f"def {test_name}():\n    {indented}"
            else:
                final_test = reformat_case_byrules(body, test_name)

            if not getattr(args, "strict_float", False):
                final_test = soften_float_asserts(final_test)

            if not _is_valid_python(final_test):
                raise KeepRunningError("LLM test syntax error")

            # 스위트 구성 후보
            cand_suite = "\n\n".join(generated_tests + [final_test])

            # 검증 실행
            vres = validator.validate_and_measure(source_code, cand_suite, func_name)
            if vres.error:
                raise KeepRunningError(f"validation error: {vres.error.strip()}")

            # 커버리지 수치 (0~1 스케일로 비교)
            pb = vres.total_branch_coverage / 100.0
            pl = vres.total_line_coverage / 100.0
            cur_b = current_branch_cov / 100.0
            cur_l = current_line_cov / 100.0

            # 개선/악화 판단
            improved_missing = (len(vres.missing_branches) <
                                len(coverage_details.get("missing_branches", []))) if coverage_details else True
            improved_b = (pb - cur_b) > BR_EPS or improved_missing
            line_ok = (pl + LINE_EPS) >= cur_l
            worsened = (pb < cur_b - BR_EPS) or (pl < cur_l - LINE_EPS)

            if worsened:
                # 악화: 스위트에 추가하지 않음. 로그만 남김.
                stall_consec += 1
                if logger:
                    loss = 0.7*(1-pb) + 0.3*(1-pl)
                    logger.log("INFO", f"[커버리지] Branch {cur_b*100:.2f}%→{pb*100:.2f}% | Line {cur_l*100:.2f}%→{pl*100:.2f}% | worsened")
                    logger.log_csv([
                        func_name, i+1, 0, f"{pb:.6f}", f"{pl:.6f}", f"{loss:.6f}",
                        "", "", len(vres.missing_branches), len(vres.missing_lines), len(generated_tests), "worsened"
                    ])
                    logger.log_jsonl({"iter": i+1, "accepted": False, "branch_cov": pb, "line_cov": pl, "note": "worsened"})
                if _early_exit_ok(stall_consec, args):
                    if logger: logger.log("INFO", f"[EARLY-EXIT] 오류/악화 연속 {stall_consec}회 → 종료.")
                    break
                continue

            if improved_b and line_ok:
                # 개선: 채택
                generated_tests.append(final_test)
                current_branch_cov = vres.total_branch_coverage
                current_line_cov = vres.total_line_coverage
                coverage_details = {"missing_branches": vres.missing_branches, "missing_lines": vres.missing_lines}
                stall_consec = 0

                # best 스냅샷 갱신 (항상 "최고값" 기준으로)
                if current_branch_cov > best_b + 1e-6 or current_line_cov > best_l + 1e-6:
                    best_b, best_l = current_branch_cov, current_line_cov
                    best_suite = "\n\n".join(generated_tests)
                    if logger:
                        Path(logger.run_dir, f"best_tests_iter_{i+1}.py").write_text(best_suite, encoding="utf-8")
                note = "accepted"
            else:
                # 개선 없음: 스위트에는 추가(kept-no-worse). 커버리지 상태는 유지.
                generated_tests.append(final_test)
                note = "kept-no-worse"

            if logger:
                loss = 0.7*(1-pb) + 0.3*(1-pl)
                logger.log("INFO", f"[커버리지] Branch {cur_b*100:.2f}%→{pb*100:.2f}% | Line {cur_l*100:.2f}%→{pl*100:.2f}% | {note}")
                logger.log_csv([
                    func_name, i+1, int(note=="accepted"), f"{pb:.6f}", f"{pl:.6f}", f"{loss:.6f}",
                    "", "", len(vres.missing_branches), len(vres.missing_lines), len(generated_tests), note
                ])
                logger.log_jsonl({"iter": i+1, "accepted": (note=="accepted"), "branch_cov": pb, "line_cov": pl, "note": note})

            if _early_exit_ok(stall_consec, args):
                if logger: logger.log("INFO", f"[EARLY-EXIT] 오류/악화 연속 {stall_consec}회 → 종료.")
                break

        except KeepRunningError as e:
            # 예상 가능한 오류: 기록 후 계속 진행
            stall_consec += 1
            log_exception(logger, f"iter {i+1}", e)
            if logger:
                logger.log_csv([
                    func_name, i+1, 0, f"{current_branch_cov/100:.6f}", f"{current_line_cov/100:.6f}",
                    "N/A", "", "",
                    len(coverage_details.get('missing_branches', [])) if coverage_details else "N/A",
                    len(coverage_details.get('missing_lines', [])) if coverage_details else "N/A",
                    len(generated_tests), "iter-error"
                ])
                logger.log_jsonl({"iter": i+1, "accepted": False,
                                  "branch_cov": current_branch_cov/100,
                                  "line_cov": current_line_cov/100,
                                  "note": "iter-error"})
            if _early_exit_ok(stall_consec, args):
                if logger: logger.log("INFO", f"[EARLY-EXIT] 오류/악화 연속 {stall_consec}회 → 종료.")
                break
            continue
        except Exception as e:
            # 알 수 없는 예외도 전체 실행은 중단하지 않음
            stall_consec += 1
            log_exception(logger, f"iter {i+1} (unexpected)", e)
            if _early_exit_ok(stall_consec, args):
                if logger: logger.log("INFO", f"[EARLY-EXIT] 예기치 못한 오류 연속 {stall_consec}회 → 종료.")
                break
            continue

    # 최종 스냅샷 정리: 항상 "best" 기준으로 사용
    if not best_suite:
        # 혹시 best가 한 번도 갱신 안 된 경우, 현재 스위트/커버리지 사용
        best_suite = "\n\n".join(generated_tests)
        best_b, best_l = current_branch_cov, current_line_cov

    if logger:
        best_path = Path(logger.run_dir, f"{func_name}_best_tests.py")
        best_path.write_text(best_suite, encoding="utf-8")
        logger.log("INFO", f"최종 Branch {best_b:.2f}% | Line {best_l:.2f}%")
        logger.log_problem_result({
            "func_name": func_name,
            "status": "completed",
            "total_iterations": i+1,
            "final_branch_coverage": best_b,   # percent 스케일 유지
            "final_line_coverage": best_l,     # percent 스케일 유지
            "missing_branches": coverage_details.get("missing_branches", []) if coverage_details else "N/A",
            "missing_lines": coverage_details.get("missing_lines", []) if coverage_details else "N/A",
            "best_tests_file": f"{func_name}_best_tests.py"
        })

    return {
        "task_num": task_num,
        "func_name": func_name,
        "code": source_code,
        "generated_tests": generated_tests,
        "final_branch_coverage": best_b,  # 최종 결과도 항상 best 값 사용
        "final_line_coverage": best_l
    }

# ===================== 메인 =====================

if __name__ == '__main__':
    try:
        import argparse
        from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
        import torch

        parser = argparse.ArgumentParser()
        parser.add_argument('--model', default='Qwen/CodeQwen1.5-7B-Chat')
        parser.add_argument('--dataset', default='data/leetcode-py.jsonl')
        parser.add_argument('--out_dir', default='orchestrator_results')
        parser.add_argument('--seed', type=int, default=44)
        parser.add_argument('--num_tests', type=int, default=1)
        parser.add_argument('--temperature', type=float, default=0.4)
        parser.add_argument('--max_tokens', type=int, default=2048)
        parser.add_argument('--timeout', type=int, default=60)
        parser.add_argument('--target_coverage', type=float, default=85.0)
        parser.add_argument('--max_iterations', type=int, default=20)
        parser.add_argument('--extra_attempts_limit', type=int, default=5)
        parser.add_argument('--system_path', default='prompt/system.txt')
        parser.add_argument('--base_prompt_path', default='prompt/template_base.txt')
        # 추가 옵션
        parser.add_argument('--log_level', default='INFO')
        parser.add_argument('--keep_tmp', action='store_true')
        parser.add_argument('--line_fuzz', action='store_true')
        parser.add_argument('--branch_fuzz', action='store_true')
        parser.add_argument('--mr', action='store_true')
        parser.add_argument('--patience', type=int, default=3)           # 0 이면 조기종료 비활성
        parser.add_argument('--stagnation_eps', type=float, default=1e-6)
        parser.add_argument('--strict_float', action='store_true')
        # dtype/device
        parser.add_argument('--dtype', choices=["auto","float16","bfloat16","float32"], default="auto")
        parser.add_argument('--device_map', default="auto")
        # resume
        parser.add_argument('--resume', action='store_true', help='기존 결과 파일에서 마지막 항목 제거 후 그 항목부터 재시작')

        args = parser.parse_args()

        # 전역 시드
        print(f"[INFO] seed={args.seed}")
        set_global_seed(args.seed)

        # 결정론 환경 권장 설정
        os.environ.setdefault("PYTHONHASHSEED", str(args.seed))
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")

        # 모델 로딩
        print("모델 로딩 중...")
        access_token = os.getenv("HUGGINGFACE_TOKEN")

        if args.dtype == "float16":
            dtype = torch.float16
        elif args.dtype == "bfloat16":
            dtype = torch.bfloat16
        elif args.dtype == "float32":
            dtype = torch.float32
        else:
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        model = AutoModelForCausalLM.from_pretrained(
            args.model, token=access_token, torch_dtype=dtype,
            trust_remote_code=True, device_map=args.device_map
        )
        tokenizer = AutoTokenizer.from_pretrained(
            args.model, token=access_token, trust_remote_code=True
        )
        generator_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer)

        if torch.cuda.is_available():
            device = f"cuda:{torch.cuda.current_device()}"
            print(f"Device set to use {device}")
        else:
            print("Device set to CPU")

        print("모델 로딩 완료.")

        # 데이터 로딩
        dataset = read_jsonl(args.dataset)

        # 출력 경로
        output_dir = Path(args.out_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 실행 태그/로그 파일
        tag = f"{args.model.split('/')[-1]}_seed{args.seed}"
        iter_log_path = output_dir / f"iter_logs_{tag}.jsonl"
        results_path = output_dir / f"intelligent_tests_{tag}.jsonl"
        if iter_log_path.exists():
            iter_log_path.unlink()  # 새 실행마다 초기화

        # 프롬프트 로딩
        base_prompt_template = open(args.base_prompt_path, encoding="utf-8").read()
        system_message = open(args.system_path, encoding="utf-8").read().format(lang='python')

        # 로거 생성
        logger = RunLogger(output_dir, log_level=args.log_level, keep_tmp=args.keep_tmp)

        # --- Resume 로직 ---
        start_index = 0
        all_results: List[dict] = []
        last_target_func: Optional[str] = None

        if args.resume and results_path.exists():
            try:
                prev = read_jsonl(results_path)  # JSONL 라인별 dict 목록
            except Exception:
                prev = []
            if prev:
                # 마지막 항목 제거
                last = prev.pop()
                last_target_func = last.get("func_name")
                # 남은 항목만 다시 기록
                write_jsonl(prev, results_path)
                all_results = prev  # 이어서 여기서부터 쌓음

                # 데이터셋에서 마지막 func_name의 인덱스를 찾아 그 문제부터 재시작
                if last_target_func:
                    name_to_idx = {s['func_name']: i for i, s in enumerate(dataset)}
                    if last_target_func in name_to_idx:
                        start_index = name_to_idx[last_target_func]
                        print(f"[RESUME] '{last_target_func}'부터 재시작 (index={start_index})")
                    else:
                        print(f"[RESUME] 기존 결과의 func_name '{last_target_func}'가 데이터셋에 없음. 0부터 재시작.")
                        start_index = 0
            else:
                print("[RESUME] 기존 결과 없음. 새로 시작.")
        else:
            # 새 실행이면 결과 파일 초기화
            if results_path.exists():
                results_path.unlink()

        # 에이전트
        analyst = AnalystAgent()
        strategist = StrategistAgent(base_prompt_template, analyst, max_failures_per_branch=2)

        # 실행
        total = len(dataset)
        for idx in range(start_index, total):
            sample_program = dataset[idx]
            print(f"\n\n==================== 문제 {idx+1}/{total} ({sample_program['func_name']}) 시작 ====================")
            if 'task_num' not in sample_program:
                sample_program['task_num'] = idx + 1

            run_args = argparse.Namespace(
                model=args.model,
                num_tests=args.num_tests,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                seed=args.seed,
                keep_tmp=args.keep_tmp,
                line_fuzz=args.line_fuzz,
                branch_fuzz=args.branch_fuzz,
                mr=args.mr,
                patience=args.patience,
                stagnation_eps=args.stagnation_eps,
                strict_float=args.strict_float,
            )
            try:
                result = run_intelligent_test_generation(
                    sample_program, run_args, generator_pipeline, strategist,
                    target_coverage=args.target_coverage,
                    max_iterations=args.max_iterations,
                    extra_attempts_limit=args.extra_attempts_limit,
                    iter_log_path=iter_log_path,
                    logger=logger
                )
            except Exception as e:
                # 문제 레벨에서 죽지 않게 기록 후 계속
                log_exception(logger, f"problem {idx+1} ({sample_program['func_name']})", e)
                result = {
                    "task_num": sample_program['task_num'],
                    "func_name": sample_program['func_name'],
                    "code": sample_program.get('python_solution', ''),
                    "generated_tests": [],
                    "final_branch_coverage": 0.0,
                    "final_line_coverage": 0.0,
                    "error": f"{type(e).__name__}: {e}"
                }

            all_results.append(result)
            write_jsonl(all_results, results_path)

        # 요약 출력
        try:
            lines = [r.get("final_line_coverage", 0.0) for r in all_results]
            branches = [r.get("final_branch_coverage", 0.0) for r in all_results]
            avg_line = float(np.mean(lines)) if lines else 0.0
            avg_branch = float(np.mean(branches)) if branches else 0.0
            print("\n--- 전체 요약 ---")
            print(f"Average Line Coverage: {avg_line/100:.6f}")
            print(f"Average Branch Coverage: {avg_branch/100:.6f}")
        except Exception as e:
            print(f"[WARN] 요약 계산 실패: {e}")

        print("\n모든 작업 완료.")

    except KeyboardInterrupt:
        print("\n[INFO] 사용자 중단 감지. 가능한 범위 내에서 정리 후 종료합니다.")
    except Exception as e:
        try:
            print(f"[FATAL] {type(e).__name__}: {e}")
        finally:
            pass