# single_generate.py
# Enhanced single-model coverage generator with branch-first + line-guard policy and early-exit.
# Includes: universal line fuzz, branch fuzz, metamorphic preamble, patience-based early stop.
# [NEW] Added subprocess timeout handling.
# [NEW] Added real-time *problem-level* results logging to `problem_results.jsonl` (like cov_tests.jsonl).
# [NEW] Added 'func_name' to metrics.csv.
# [FIX] Re-added missing '_is_valid_python' helper function.
# [MOD] Removed --resume_dir logic. Every run starts fresh in a new timestamped directory.
#
# Usage example:
#   python single_generate.py \
#       --model Qwen/CodeQwen1.5-7B-Chat \
#       --dataset data/leetcode-py.jsonl \
#       --base_prompt prompt/template_base.txt \
#       --system_prompt prompt/system.txt \
#       --out_dir orchestrator_results \
#       --num_tests 3 --max_iterations 30 \
#       --log_level INFO --line_fuzz --branch_fuzz --mr --patience 3 \
#       --max_tokens 2048
#
# Outputs:
#   - run.log / iterations.jsonl (real-time per iter) / metrics.csv (real-time per iter)
#   - problem_results.jsonl (real-time per problem)
#   - [func_name]_best_tests.py (per problem)
#   - artefacts/iter_XX/ (failure details)

import os, re, ast, csv, json, bisect, shutil, random, tempfile, subprocess, math
from pathlib import Path
from argparse import ArgumentParser, Namespace
from datetime import datetime
from collections import deque

import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer

# data_utils.py와 format_.py가 이 파일과 같은 디렉토리에 있다고 가정합니다.
from data_utils import read_jsonl, write_jsonl
from format_ import remove_extra, reformat_case_byrules

# ===================== Config =====================

MODELS_NO_SYS = [
    "google/gemma-1.1-7b-it",
    "bigcode/starcoder2-15b-instruct-v0.1",
    "mistralai/Mistral-7B-Instruct-v0.3",
]
# 접두사 일치도 허용하도록 변환
def _use_no_sys(model_id: str) -> bool:
    mids = [m.lower() for m in MODELS_NO_SYS]
    mid = model_id.lower()
    return any(mid == m or mid.startswith(m.rsplit("-", 1)[0]) for m in mids)

# [!!!] 지침 강화 (하드코딩 방지)
ASSERT_GUIDELINES = """
TEST WRITING GUIDELINES (VERY IMPORTANT):
- **Do NOT hardcode expected answers. Compute them dynamically.**
- **WRONG (Hardcoded):**
  assert solution.findMedianSortedArrays([1, 2], [3, 4]) == 2.5
- **CORRECT (Dynamic Calculation):**
  nums1 = [1, 2]
  nums2 = [3, 4]
  combined = sorted(nums1 + nums2)
  expected = (combined[1] + combined[2]) / 2.0
  assert abs(solution.findMedianSortedArrays(nums1, nums2) - expected) < 1e-9

- For floating-point values: assert abs(got - expected) < 1e-9
- Include at least one edge case.
- Each test must be a standalone def test_...():
- In one test, you may call the target multiple times to explore multiple branches.
"""

# [!!!] FIX: 누락되었던 _is_valid_python 함수를 여기에 다시 추가
def _is_valid_python(src: str) -> bool:
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False

# [!!!] 정규식 수정 (코드 블록 추출 강화)
def _strip_markdown_fences(raw_text: str) -> str:
    """Strips markdown code fences (```python ... ```) from raw LLM output."""
    # ```python ... ``` 또는 ``` ... ``` 패턴을 찾습니다.
    pattern = r"```(?:python)?\s*\n(.*?)\n```"
    
    match = re.search(pattern, raw_text, re.DOTALL | re.MULTILINE)
    
    if match:
        # 마크다운 블록 안의 코드만 반환합니다.
        return match.group(1).strip()
    
    # Fallback: 마크다운 블록이 없으면, 전체 텍스트에서 코드처럼 보이는 부분을 시도
    lines = raw_text.splitlines()
    code_lines = []
    in_code = False
    for line in lines:
        stripped_line = line.strip()
        if stripped_line.startswith("def test") or stripped_line.startswith("assert "):
            in_code = True
        if in_code and stripped_line and not stripped_line.startswith("#"):
             code_lines.append(line)
        elif in_code and not stripped_line: # 코드 중간의 빈 줄은 허용
            code_lines.append(line)
            
    if code_lines:
        return "\n".join(code_lines).strip()

    # Fallback 2: 마크다운 블록이 없으면, 그냥 양쪽 공백만 제거합니다.
    return raw_text.strip()

# ===================== AST branch analyzer =====================
def analyze_branches(src):
    try:
        t = ast.parse(src); br = {}
    except SyntaxError as e:
        print(f"CRITICAL: Failed to parse source code for branch analysis: {e}")
        print("Source snapshot:\n", src[:1000])
        return {} # 파싱 실패 시 빈 맵 반환
        
    for n in ast.walk(t):
        if isinstance(n, ast.If): br[n.lineno] = ast.unparse(n.test).strip()
        elif isinstance(n, ast.While): br[n.lineno] = ast.unparse(n.test).strip()
        elif isinstance(n, ast.For): br[n.lineno] = "loop"
    return br

def nearest_branch_line(keys, line):
    # 상/하단 중 더 가까운 라인 선택
    if not keys: return None
    pos = bisect.bisect_left(keys, line)
    candidates = []
    if pos > 0: candidates.append(keys[pos-1])
    if pos < len(keys): candidates.append(keys[pos])
    if not candidates: return None
    return min(candidates, key=lambda k: abs(k - line))

def _excerpt(src, line, radius=2):
    lines = src.splitlines(); i0 = max(0, line-1-radius); i1 = min(len(lines), line-1+radius+1)
    return "\n".join(f"{i+1:>4}: {lines[i]}" for i in range(i0,i1))

# ===================== Logging =====================
class RunLogger:
    # [!!!] 수정: Logger가 base_out_dir을 받아 새 타임스탬프 디렉토리를 생성
    def __init__(self, base_out_dir: Path, log_level="INFO", keep_tmp=False):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = base_out_dir / f"run_{ts}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        self.keep_tmp = keep_tmp
        self.log_path = self.run_dir / "run.log"; self.jsonl_path = self.run_dir / "iterations.jsonl"
        self.csv_path = self.run_dir / "metrics.csv"
        # [!!!] NEW: 실시간 문제별 결과 JSONL 파일 (cov_tests.jsonl 처럼)
        self.problem_results_path = self.run_dir / "problem_results.jsonl"
        
        self.level = {"DEBUG":10,"INFO":20,"WARN":30,"ERROR":40}.get(log_level.upper(),20)
        
        # [!!!] 수정: 'func_name' 열을 CSV 헤더에 추가
        # 파일이 존재하지 않을 때만 헤더를 씁니다.
        if not self.csv_path.exists():
            with open(self.csv_path,"w",newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["func_name", "iter","accepted","branch_cov","line_cov","loss","target_line","target_cond",
                                        "num_missing_branches","num_missing_lines","num_tests_in_suite","note"])
    def log(self, lvl,msg):
        if {"DEBUG":10,"INFO":20,"WARN":30,"ERROR":40}.get(lvl,20)<self.level: return
        line=f"[{datetime.now().strftime('%H:%M:%S')}][{lvl}] {msg}\n"
        # [!!!] 수정: 'a' (append) 모드로 변경
        with open(self.log_path,"a",encoding="utf-8") as f:f.write(line)
        print(line,end="")
    
    # (실시간 이터레이션)
    def log_jsonl(self,obj): 
        with open(self.jsonl_path,"a",encoding="utf-8") as f:
            f.write(json.dumps(obj,ensure_ascii=False)+"\n")
    
    # (실시간 이터레이션)
    def log_csv(self,row):
        with open(self.csv_path,"a",newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
            
    # [!!!] NEW: (실시간 문제별)
    def log_problem_result(self,obj):
        """Logs the final result of a single problem to the problem_results.jsonl file."""
        with open(self.problem_results_path,"a",encoding="utf-8") as f:
            f.write(json.dumps(obj,ensure_ascii=False)+"\n")
            
    def artefact_dir(self, iter_idx:int) -> Path:
        p = self.run_dir / "artefacts" / f"iter_{iter_idx:02d}"
        p.mkdir(parents=True, exist_ok=True)
        return p

# ===================== Coverage Runner =====================
def _find_under_test_entry(files):
    # coverage.json "files" map에서 under_test.py 엔트리 찾아오기
    if "under_test.py" in files: return files["under_test.py"]
    for k,v in files.items():
        if k.endswith("/under_test.py") or k.endswith("\\under_test.py"): return v
    return None

def run_pytest_cov(src, tests, logger, iter_idx=None, temp_dir=None, keep_tmp=False, use_pytest_cov=True):
    own=False
    if temp_dir is None: temp_dir=tempfile.mkdtemp(prefix="covrun_"); own=True
    else:
        if os.path.exists(temp_dir): shutil.rmtree(temp_dir)
        os.makedirs(temp_dir)
    art_dir = logger.artefact_dir(iter_idx) if iter_idx is not None else None

    try:
        Path(temp_dir,"under_test.py").write_text(src, encoding="utf-8")
        tg = Path(temp_dir,"test_generated.py"); tg.write_text(
            # 테스트 파일 상단에 공통 시드 고정 (플레이크 완화)
            "import random; random.seed(1337)\n"
            "try:\n from under_test import Solution as _TargetClass\nexcept: _TargetClass=None\n"
            "try:\n from under_test import *\nexcept: pass\n\n"+tests, encoding="utf-8")

        env=os.environ.copy()
        env["PYTHONHASHSEED"]="0"
        # pytest-cov 경로/설치에 민감 → 분기
        if use_pytest_cov:
            env.pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD", None) # cov 로딩 허용
            cmd=["pytest","-q","--maxfail=1","-p","pytest_cov",
                 "--cov=under_test","--cov-branch","--cov-report=json:coverage.json","test_generated.py"]
        else:
            env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]="1"
            cmd=["pytest","-q","--maxfail=1","test_generated.py"]

        # [!!!] 시작: 타임아웃 예외 처리 (이전 요청)
        res = None
        timeout_seconds = 180
        try:
            res = subprocess.run(cmd,cwd=temp_dir,capture_output=True,text=True,timeout=timeout_seconds,env=env)
        except subprocess.TimeoutExpired as e:
            logger.log("ERROR", f"Pytest execution timed out after {timeout_seconds} seconds for iter {iter_idx}.")
            if art_dir:
                stdout_data = e.stdout.decode(encoding='utf-8', errors='ignore') if e.stdout else ""
                stderr_data = e.stderr.decode(encoding='utf-8', errors='ignore') if e.stderr else ""
                (art_dir/"pytest_timeout.txt").write_text(
                    f"Timeout after {e.timeout}s\n\nSTDOUT:\n{stdout_data}\n\nSTDERR:\n{stderr_data}", 
                    encoding="utf-8"
                )
            return None # 실패로 처리하고 종료
        # [!!!] 끝: 타임아웃 예외 처리
            
        if art_dir:
            (art_dir/"pytest_stdout.txt").write_text(res.stdout[-20000:], encoding="utf-8")
            (art_dir/"pytest_stderr.txt").write_text(res.stderr[-20000:], encoding="utf-8")

        cov_json=Path(temp_dir)/"coverage.json"
        if not cov_json.exists() and use_pytest_cov:
            logger.log("WARN","coverage.json not found (pytest-cov). Falling back to coverage CLI.")
            # fallback: coverage run/json (브랜치 계측 포함)
            env2 = env.copy()
            env2["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"

            try:
                res1 = subprocess.run(
                    ["coverage", "run", "--branch", "-m", "pytest", "-q", "--maxfail=1", "test_generated.py"],
                    cwd=temp_dir, capture_output=True, text=True, timeout=240, env=env2
                )
                res2 = subprocess.run(
                    ["coverage", "json", "-o", "coverage.json"],
                    cwd=temp_dir, capture_output=True, text=True, timeout=120, env=env2
                )
            except subprocess.TimeoutExpired as e:
                logger.log("ERROR", f"Coverage fallback execution timed out after {e.timeout} seconds for iter {iter_idx}.")
                if art_dir:
                    stdout_data = e.stdout.decode(encoding='utf-8', errors='ignore') if e.stdout else ""
                    stderr_data = e.stderr.decode(encoding='utf-8', errors='ignore') if e.stderr else ""
                    (art_dir/"coverage_timeout.txt").write_text(
                        f"Timeout after {e.timeout}s\n\nSTDOUT:\n{stdout_data}\n\nSTDERR:\n{stderr_data}", 
                        encoding="utf-8"
                    )
                return None # 실패로 처리

            if art_dir:
                (art_dir / "coverage_run_stdout.txt").write_text(res1.stdout[-20000:], encoding="utf-8")
                (art_dir / "coverage_run_stderr.txt").write_text(res1.stderr[-20000:], encoding="utf-8")
                (art_dir / "coverage_json_stdout.txt").write_text(res2.stdout[-20000:], encoding="utf-8")
                (art_dir / "coverage_json_stderr.txt").write_text(res2.stderr[-20000:], encoding="utf-8")

        if not cov_json.exists():
            # [!!!] 수정: pytest가 실패했으나 (예: AssertionError), coverage.json이 *생성*되는 경우를 대비
            # pytest_cov는 테스트 실패 시에도 cov-json을 생성하는 경우가 많음.
            if res.returncode != 0:
                 logger.log("WARN", f"Pytest failed (returncode={res.returncode}). Coverage data might be incomplete.")
            else:
                logger.log("ERROR","coverage.json generation failed and pytest reported success (returncode=0).")
                return {"branch_cov":0.0,"line_cov":0.0,"missing_branches":[],"missing_lines":[],"raw_totals":{}}

        # [!!!] 수정: coverage.json이 비어있거나, 'files' 키가 없는 경우 처리
        try:
            data=json.loads(cov_json.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
             logger.log("ERROR",f"coverage.json exists but is empty or invalid. Pytest returncode: {res.returncode}")
             return {"branch_cov":0.0,"line_cov":0.0,"missing_branches":[],"missing_lines":[],"raw_totals":{}}

        files=data.get("files",{})
        ut=_find_under_test_entry(files)
        if not ut:
            logger.log("ERROR","'under_test.py' entry not found in coverage.json")
            return {"branch_cov":0.0,"line_cov":0.0,"missing_branches":[],"missing_lines":[],"raw_totals":{}}

        # --- 핵심 수정: 파일별 summary로 커버리지 계산 ---
        sumry = ut.get("summary", {})
        nb = float(sumry.get("num_branches", 0) or 0)
        cb = float(sumry.get("covered_branches", 0) or 0)
        ns = float(sumry.get("num_statements", 0) or 0)
        cs = float(sumry.get("covered_lines", 0) or 0)

        # 분모 0이면 0.0으로 (100% 처리 X)
        branch_cov = (cb/nb) if nb > 0 else 0.0
        line_cov   = (cs/ns) if ns > 0 else 0.0

        # robust parse for missing branches/lines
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
        ml_raw = ut.get("missing_lines", []) or []
        missing_lines = sorted({int(x if not isinstance(x, (list, tuple)) else x[0]) for x in ml_raw}) if ml_raw else []

        if keep_tmp:
            snap = Path(temp_dir).name
            shutil.copy2(cov_json, Path(logger.run_dir)/f"coverage_snapshot_{snap}.json")
        if art_dir:
            shutil.copy2(tg, art_dir/"test_generated.py")
            if cov_json.exists():
                shutil.copy2(cov_json, art_dir/"coverage.json")

        return {
            "branch_cov": branch_cov,
            "line_cov":   line_cov,
            "missing_branches": sorted(set(missing_branches)),
            "missing_lines":    missing_lines,
            "raw_totals": sumry
        }
    finally:
        if not keep_tmp and own and os.path.exists(temp_dir): shutil.rmtree(temp_dir)

# ===================== Prompt builder =====================
def build_targeted_prompt(base, prog, branch_map, cov_info, fail_counts, max_fail=2):
    base_prompt=base.format(lang="python",program=prog["python_solution"],description=prog.get("description",""),func_name=prog["func_name"])+"\n\n"+ASSERT_GUIDELINES
    missing=cov_info.get("missing_branches") if cov_info else None
    if missing:
        keys=sorted(branch_map.keys())
        for raw in sorted(missing):
            snap=raw if raw in branch_map else nearest_branch_line(keys,raw)
            if snap and fail_counts.get(snap,0)<max_fail:
                fail_counts[snap]=fail_counts.get(snap,0)+1
                cond=branch_map.get(snap)
                snippet=_excerpt(prog["python_solution"],snap)
                extra=(f"\n\n[Code excerpt around line {snap}]\n{snippet}\n\nIMPORTANT TASK:\n"
                       f"- Generate a test that covers both outcomes of condition `{cond}` at line {snap}.\n"
                       f"- Call the function twice in one test (True and False cases).\n")
                return base_prompt+extra,snap,cond
    return base_prompt,None,None

# ===================== LLM call =====================

def _trim_chat(hist, max_turns=6):
    # system 1개 + 최근 user/assistant 페어만 유지
    sys = [m for m in hist if m["role"]=="system"][:1]
    tail = [m for m in hist if m["role"]!="system"][-2*max_turns:]
    return sys + tail

def chat_generate(gen,args,sys_msg,base,hist):
    model=args.model
    if not hist:
        if _use_no_sys(model): hist=[{"role":"user","content":sys_msg+base}]
        else: hist=[{"role":"system","content":sys_msg},{"role":"user","content":base}]
    prompt=gen.tokenizer.apply_chat_template(_trim_chat(hist, max_turns=6),tokenize=False,add_generation_prompt=True)
    out=gen(
        prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        do_sample=True,
        top_p=0.9,
        repetition_penalty=1.12,
        eos_token_id=gen.tokenizer.eos_token_id,
        return_full_text=False
    )
    gen_text=out[0]["generated_text"]; follow=[{"role":"assistant","content":gen_text},{"role":"user","content":"Generate another test"}]
    return gen_text,follow

def soften_float_asserts(txt,eps=1e-9):
    # RHS가 순수 숫자 리터럴인 동치만 abs 비교로 완화
    lhs=r"[A-Za-z_][A-Za-z0-9_().+\-/*\s]*"
    num=r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    pat=rf"(?m)^\s*assert\s+\(?\s*({lhs})\s*\)?\s*==\s*({num})\s*$"
    return re.sub(pat,rf"assert abs(\1 - \2) < {eps}",txt)

# [!!!] 수정: 1_l -> 1-l (SyntaxError 수정)
def compute_loss(b,l,w_b,w_l): return w_b*(1-b)+w_l*(1-l)

# ===================== Preambles =====================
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
'''

def generate_branch_fuzz_preamble(fn):
    """
    Branch-focused fuzzing preamble (확장판, 시드 고정)
    """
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
'''

def generate_mr_preamble(fn):
    """
    Metamorphic Testing preamble (확장판, 보수적 가드 + 시드 고정)
    """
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

    # 1) 순열/역순 불변(길이/다중집합 가드)
    for base in nums:
        x = list(base); y = list(base); random.shuffle(y); xr = list(reversed(x))
        rx, ry, rr = _call(x), _call(y), _call(xr)
        lx, ly, lr = _safe_len(rx), _safe_len(ry), _safe_len(rr)
        if lx is not None and ly is not None: assert lx == ly
        if lx is not None and lr is not None: assert lx == lr
        if _iterable(rx) and _iterable(ry):
            bx, by = _as_bag(rx), _as_bag(ry)
            if bx is not None and by is not None: assert bx == by

    # 2) 문자열 변형 관계 (타입 일관성 가드만)
    for s in strs:
        r0 = _call(s); r1 = _call(s.strip()); r2 = _call(s.lower()); r3=_call(s.upper()); r4=_call(s+s)
        # 강한 타입 단정을 지양: 호출만으로 분기/라인 확보

    # 3) 집합/딕셔너리 키 순서 불변(타입/호출 가드)
    for s in sets_:
        _ = (_call(s), _call(set(s)))
    for d in maps:
        r0 = _call(d)
        d2 = dict(reversed(list(d.items()))) if d else d
        r1 = _call(d2)
'''

# ===================== Core orchestration =====================
# [!!!] 수정: 함수가 최종 결과를 반환하도록 변경 (JSONL 로깅용)
def run_coverage_optimized_generation(prog,args,gen,base,sys,logger):
    src=prog["python_solution"]; fn=prog["func_name"]
    br_map=analyze_branches(src); logger.log("INFO",f"[분석] 분기 {len(br_map)}개 발견: {br_map}")
    hist=[]; fails={}; gens=[]
    if args.line_fuzz: gens.append(generate_universal_line_fuzz_preamble(fn))
    if args.mr: gens.append(generate_mr_preamble(fn))
    if args.branch_fuzz: gens.append(generate_branch_fuzz_preamble(fn))
    cov=None; cur_b=cur_l=0.0

    LINE_EPS = 0.001
    BR_EPS   = args.stagnation_eps
    stall_consec = 0
    hist_b, hist_l = [], []
    
    total_iterations = 0 # [!!!] NEW: 총 이터레이션 카운트

    for i in range(args.max_iterations):
        total_iterations = i + 1
        logger.log("INFO",f"--- [시도 {i+1}/{args.max_iterations}] ---")
        all_cov = cov and not cov.get("missing_branches")
        
        # [수정 1] (기존 로직)
        # 성공 조건을 'target_coverage'가 아닌 '모든 브랜치 커버'로 변경
        # (단, 최소 1회 실행 후 체크)
        if i > 0 and all_cov:
            logger.log("INFO",f"모든 브랜치 커버 달성 → 종료"); break
        # [수정 1 끝] ---

        base_p,tgt,cond=build_targeted_prompt(base,prog,br_map,cov or {},fails)
        
        # --- [수정 2 - 요청사항 적용] ---
        # 실패 조건: 더 이상 공략할 타겟이 없는 경우 (타겟 고갈)
        # (단, 3회 실행 후(i > 2), 아직 모든 브랜치가 커버되지 않았을 때)
        if i > 2 and tgt is None and not all_cov:
            logger.log("INFO",f"[EARLY-EXIT] 3회 시도 후 공략 가능한 브랜치가 없거나 모두 실패하여 종료합니다.")
            break
        # --- [수정 2 끝] ---
            
        raw=[]
        for _ in range(args.num_tests):
            t,delta=chat_generate(gen,args,sys,base_p,hist); hist.extend(delta); raw.append(t)

        # 후보 구성 (AST 검증 + no-op 보강)
        cand = gens[:]
        skipped = 0
        
        # [!!!] 시작: 테스트 래핑 로직 (이전과 동일)
        for j, r in enumerate(raw):
            # 1. (수정된) _strip_markdown_fences로 코드만 추출
            cleaned_r = _strip_markdown_fences(r)
            
            # 2. (format_.py) remove_extra로 앞뒤 불필요한 라인 제거 시도
            f_body = remove_extra(cleaned_r, fn)
            
            test_name = f"test_{fn}_{i}_{j}"
            
            # 3. 'def test' 래퍼가 없는지 확인
            if not f_body.strip().startswith("def test"):
                # 'def test'가 없으면, 래퍼 함수와 'solution' 인스턴스화를 추가
                if "solution." in f_body:
                    indented_body = "\n    ".join(f_body.strip().splitlines())
                    f = (
                        f"def {test_name}():\n"
                        f"    solution = None\n" # 기본값
                        f"    if _TargetClass:\n"
                        f"        solution = _TargetClass()\n"
                        f"    {indented_body}"
                    )
                else:
                    indented_body = "\n    ".join(f_body.strip().splitlines())
                    f = f"def {test_name}():\n    {indented_body}"
            else:
                # 'def test'가 이미 있으면, (format_.py) reformat_case_byrules만 호출
                f = reformat_case_byrules(f_body, test_name)
            
            # [!!!] 끝: 테스트 래핑 로직
            
            if not args.strict_float:
                f = soften_float_asserts(f)
            
            logger.log("DEBUG", f"Formatting result for iter {i+1}, cand {j}:\n{f}")

            # [!!!] FIX: _is_valid_python 함수 호출
            if not _is_valid_python(f):
                skipped += 1
                logger.log("WARN", f"[생성 스킵] 테스트 구문 오류로 제외: iter={i+1}, cand={j}")
                logger.log("INFO", f"Skipped invalid Python code:\n{f}") 
                continue
            cand.append(f)

        # --- [기존 수정 사항] (유효한 테스트 생성 실패 시 건너뛰기) ---
        if len(cand) == len(gens):
            logger.log("WARN", f"[시도 {i+1}] LLM이 유효한 테스트를 생성하지 못했습니다. 커버리지 측정을 건너뜁니다.")
            stall_consec += 1
            
            # [!!!] 수정: 'func_name' (fn)을 CSV 로그에 추가
            logger.log_csv([
                fn, i+1, 0, f"{cur_b:.6f}", f"{cur_l:.6f}", "N/A", tgt or "", str(cond) or "",
                len(cov.get('missing_branches',[])) if cov else "N/A",
                len(cov.get('missing_lines',[])) if cov else "N/A",
                len(gens), "skipped (no new valid tests)"
            ])
            logger.log_jsonl({"iter":i+1,"accepted":False,"branch_cov":cur_b,"line_cov":cur_l,
                             "loss":"N/A","target_line":tgt,"target_cond":cond,"note":"skipped"})

            if stall_consec >= args.patience:
                logger.log("INFO",f"[EARLY-EXIT] 유효한 테스트 생성 연속 {stall_consec}회 실패 → 종료.")
                break # 'i' (메인) 루프 종료
            
            continue # 다음 'i' (메인) 루프로 이동
        # --- [기존 수정 사항 끝] ---

        if not cand:
            logger.log("WARN", "[보강] 유효한 테스트가 없어 no-op 테스트 추가")
            cand = ["def test_noop():\n    assert True\n"]

        all_code = "\n\n".join(cand)
        
        # [!!!] 수정: run_pytest_cov가 None을 반환할 수 있음 (타임아웃 시)
        cov_r=run_pytest_cov(src,all_code,logger,iter_idx=i+1,keep_tmp=logger.keep_tmp,use_pytest_cov=True)
        if not cov_r: 
            logger.log("WARN", f"[시도 {i+1}] 커버리지 실행 실패 (타임아웃 또는 기타 오류).")
            stall_consec += 1
            
            # [!!!] 수정: 'func_name' (fn)을 CSV 로그에 추가 (실패 케이스)
            logger.log_csv([
                fn, i+1, 0, f"{cur_b:.6f}", f"{cur_l:.6f}", "N/A", tgt or "", str(cond) or "",
                len(cov.get('missing_branches',[])) if cov else "N/A",
                len(cov.get('missing_lines',[])) if cov else "N/A",
                len(cand), "skipped (coverage run failed)"
            ])
            logger.log_jsonl({"iter":i+1,"accepted":False,"branch_cov":cur_b,"line_cov":cur_l,
                             "loss":"N/A","target_line":tgt,"target_cond":cond,"note":"skipped (coverage run failed)"})

            if stall_consec>=args.patience:
                logger.log("INFO",f"[EARLY-EXIT] 커버리지 실패 연속 {stall_consec}회 → 종료.")
                break
            continue

        pb,pl=cov_r["branch_cov"],cov_r["line_cov"]; loss=compute_loss(pb,pl,args.loss_w_branch,args.loss_w_line)

        prev_missing = set(cov.get("missing_branches", [])) if cov else set()
        new_missing  = set(cov_r.get("missing_branches", []))
        red_m = len(new_missing) < len(prev_missing)

        hist_b.append(pb); hist_l.append(pl)
        win = 3
        ma_b = sum(hist_b[-win:])/min(win,len(hist_b))
        ma_l = sum(hist_l[-win:])/min(win,len(hist_l))

        imp_b = (pb - cur_b) > BR_EPS or (ma_b - cur_b) > BR_EPS
        line_ok = (pl + LINE_EPS) >= cur_l
        acc=(imp_b or red_m) and line_ok
        note="accepted" if acc else "rejected"

        if acc:
            stall_consec=0
            gens=cand; cur_b,cur_l=pb,pl; cov=cov_r
            # 스냅샷
            Path(logger.run_dir,f"best_tests_iter_{i+1}.py").write_text("\n\n".join(gens), encoding="utf-8")
        else:
            no_gain=(not imp_b) and (not red_m)
            line_same=abs(pl-cur_l)<=LINE_EPS
            if no_gain and line_same: stall_consec+=1
            else: stall_consec=0

        logger.log("INFO",f"[커버리지] branch {cur_b*100:.2f}%→{pb*100:.2f}% | line {cur_l*100:.2f}%→{pl*100:.2f}% | loss={loss:.6f} | {note}")
        
        # [!!!] 수정: 'func_name' (fn)을 CSV 로그에 추가
        logger.log_csv([fn, i+1,int(acc),f"{pb:.6f}",f"{pl:.6f}",f"{loss:.6f}",tgt or "",str(cond) or "",
                        len(cov_r.get('missing_branches',[])),len(cov_r.get('missing_lines',[])),len(cand),note])
        logger.log_jsonl({"iter":i+1,"accepted":acc,"branch_cov":pb,"line_cov":pl,"loss":loss,"target_line":tgt,"target_cond":cond})

        if stall_consec>=args.patience:
            logger.log("INFO",f"[EARLY-EXIT] 개선 없음 연속 {stall_consec}회 → 종료."); break

    # [!!!] 수정: best_tests.py 대신 [함수명]_best_tests.py로 저장
    best_test_filename = f"{fn}_best_tests.py"
    best_test_path = Path(logger.run_dir) / best_test_filename
    best_test_path.write_text("\n\n".join(gens), encoding="utf-8")
    logger.log("INFO",f"최종 브랜치 {cur_b*100:.2f}%, 라인 {cur_l*100:.2f}%")
    logger.log("INFO",f"최종 테스트 저장: {best_test_path.name}")

    # [!!!] NEW: 최종 결과 딕셔너리 반환
    return {
        "func_name": fn,
        "status": "completed",
        "total_iterations": total_iterations,
        "final_branch_coverage": cur_b,
        "final_line_coverage": cur_l,
        "missing_branches": cov.get("missing_branches", []) if cov else "N/A",
        "missing_lines": cov.get("missing_lines", []) if cov else "N/A",
        "best_tests_file": best_test_path.name
    }

# ===================== Dataset runner =====================
# [!!!] 수정: 'completed_problems' 인수 제거 (이어하기 로직 삭제)
# [!!!] 수정: run_coverage...의 반환값을 받아 실시간 JSONL 로깅
def run_dataset(dataset,args,gen,base,sys,logger):
    total = len(dataset)
    for i,s in enumerate(dataset,start=1):
        func_name = s['func_name']
            
        logger.log("INFO",f"\n{'='*20} 문제 {i}/{total}: {func_name} {'='*20}")
        
        try:
            # [!!!] NEW: 최종 결과를 받아옴
            result = run_coverage_optimized_generation(s,args,gen,base,sys,logger)
            
            # [!!!] NEW: 실시간 문제별 JSONL 저장 (cov_tests.jsonl 처럼)
            logger.log_problem_result(result)
            
        except Exception as e:
            # run_coverage_optimized_generation에서 예상치 못한 에러 발생 시
            logger.log("ERROR", f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            logger.log("ERROR", f"CRITICAL ERROR during generation for {func_name}: {e}")
            logger.log("ERROR", f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            # 에러 발생 시에도 JSONL에 기록
            logger.log_problem_result({
                "func_name": func_name,
                "status": "error",
                "error_message": str(e)
            })
            # [!!!] FIX: 스택 트레이스 출력 (디버깅용)
            import traceback
            logger.log("ERROR", traceback.format_exc())


# ===================== Loader / CLI =====================
def load_model_and_tokenizer(mid,token=None, dtype_str="auto", device_map="auto"):
    if dtype_str == "float16": dtype = torch.float16
    elif dtype_str == "bfloat16": dtype = torch.bfloat16
    elif dtype_str == "float32": dtype = torch.float32
    else:
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    model=AutoModelForCausalLM.from_pretrained(mid,token=token,trust_remote_code=True,
        torch_dtype=dtype,device_map=device_map)
    tok=AutoTokenizer.from_pretrained(mid,token=token,trust_remote_code=True)
    return model,tok

def parse_args()->Namespace:
    p=ArgumentParser()
    p.add_argument("--model",default="Qwen/CodeQwen1.5-7B-Chat")
    p.add_argument("--num_tests",type=int,default=1)
    p.add_argument("--temperature",type=float,default=0.4)
    # [!!!] 수정: max_tokens 기본값 상향 (LLM이 잘리는 문제 방지)
    p.add_argument("--max_tokens",type=int,default=2048)
    p.add_argument("--target_coverage",type=float,default=0.85)
    p.add_argument("--max_iterations",type=int,default=20)
    p.add_argument("--strict_float",action="store_true")
    p.add_argument("--dataset",default="data/leetcode-py.jsonl")
    p.add_argument("--base_prompt",default="prompt/template_base.txt")
    p.add_argument("--system_prompt",default="prompt/system.txt")
    p.add_argument("--out_dir",default="orchestrator_results")
    p.add_argument("--log_level",default="INFO")
    p.add_argument("--keep_tmp",action="store_true")
    p.add_argument("--loss_w_branch",type=float,default=0.7)
    p.add_argument("--loss_w_line",type=float,default=0.3)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--line_fuzz",action="store_true")
    p.add_argument("--mr",action="store_true")
    p.add_argument("--branch_fuzz",action="store_true")
    p.add_argument("--patience",type=int,default=3)
    p.add_argument("--stagnation_eps",type=float,default=1e-6)
    p.add_argument("--dtype",choices=["auto","float16","bfloat16","float32"],default="auto")
    p.add_argument("--device_map",default="auto")
    # [!!!] REMOVED: 이어하기 기능 인수 삭제
    # p.add_argument("--resume_dir", type=str, default=None, ...)
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True, parents=True) # out_dir은 생성
    
    # [!!!] 수정: Logger가 스스로 타임스탬프 디렉토리를 생성하도록 변경
    logger = RunLogger(out_dir, log_level=args.log_level, keep_tmp=args.keep_tmp)
    # [!!!] REMOVED: 이어하기 로직 (completed_problems, run_dir 계산 등) 모두 삭제

    # 재현성 보장
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    logger.log("INFO", "모델 로딩 중...")
    access_token = os.getenv("HUGGINGFACE_TOKEN")
    model, tokenizer = load_model_and_tokenizer(args.model, access_token, dtype_str=args.dtype, device_map=args.device_map)
    generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

    if torch.cuda.is_available():
        device = f"cuda:{torch.cuda.current_device()}"
        logger.log("INFO", f"Device set to use {device}")
    else:
        logger.log("INFO", "Device set to CPU")

    logger.log("INFO", "모델 로딩 완료.")

    # 데이터셋 및 프롬프트 로드
    dataset = read_jsonl(args.dataset)
    base_prompt_template = Path(args.base_prompt).read_text(encoding="utf-8")
    system_message = Path(args.system_prompt).read_text(encoding="utf-8").format(lang="python")


    # [!!!] 수정: 'completed_problems' 인수 없이 run_dataset 호출
    _ = run_dataset(dataset, args, generator, base_prompt_template, system_message, logger)
    logger.log("INFO", "\n모든 작업 완료.")