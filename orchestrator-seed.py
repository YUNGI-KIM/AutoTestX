# orchestrator2.py
import os
import sys
import ast
import json
import random
import shutil
import numpy as np
from pathlib import Path
from typing import Dict, Any, List
import subprocess
from dataclasses import dataclass

# --- 사용자 제공 유틸 (append 인자 없음) ---
from data_utils import read_jsonl, write_jsonl
from format_ import reformat_case_byrules, remove_extra

# --- 시스템 메시지 미지원 모델 목록 ---
MODELS_NO_SYSTEM = {
    'google/gemma-1.1-7b-it',
    'bigcode/starcoder2-15b-instruct-v0.1',
    'mistralai/Mistral-7B-Instruct-v0.3',
}

# ---------------------------
# 로컬 JSONL append 유틸
# ---------------------------
def append_jsonl_one(record: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------
# 시드 고정
# ---------------------------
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


# ---------------------------
# 채팅 템플릿 안전 적용
# ---------------------------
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


def testgeneration_multirround(args, prompt: str, system_message: str, generator):
    template_append = (
        "Generate another test method for the function under test. "
        "Your answer must be different from previous test cases and should cover different statements and branches. "
        "Return ONLY one valid pytest-style test function starting with 'def test_'. No explanation."
    )

    generated_tests = []
    model_name = getattr(args, 'model', '')
    if model_name in MODELS_NO_SYSTEM:
        messages = [{"role": "user", "content": system_message + prompt}]
    else:
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
        ]

    for _ in range(args.num_tests):
        chat_prompt = _apply_chat_template_safe(generator, messages)
        outputs = generator(
            chat_prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            do_sample=True,
            return_full_text=False,
        )
        gen = outputs[0]['generated_text']
        messages.append({"role": "assistant", "content": gen})
        messages.append({"role": "user", "content": template_append})
        generated_tests.append(gen)
    return generated_tests


# ---------------------------
# AnalystAgent
# ---------------------------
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
        return {
            "full_code": source_code,
            "branch_locations": branches
        }

    def get_condition_at_line(self, analysis_report, line_number):
        return analysis_report["branch_locations"].get(line_number)


# ---------------------------
# StrategistAgent
# ---------------------------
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
            description=program_data['description'],
            func_name=program_data['func_name']
        )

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
                additional = (
                    f"\n\nIMPORTANT ADDITIONAL TASK:\n"
                    f"Focus on covering the branch that starts at line {target_branch}. "
                )
                if condition:
                    additional += f"Choose inputs that make the condition '{condition}' evaluate to True.\n"
                print(f"[Strategist] Target line {target_branch} (attempt {self.branch_failure_count[target_branch]}/{self.max_failures_per_branch}), cond: {condition}")
                return base_prompt + additional + strict_suffix

        print("[Strategist] No eligible branches or all targets exceeded failure limit. Use base prompt.")
        return base_prompt + strict_suffix


# ---------------------------
# ValidatorAgent
# ---------------------------
@dataclass
class ValidationResult:
    total_branch_coverage: float
    total_line_coverage: float
    missing_branches: List[int]
    missing_lines: List[int]
    error: str = ""

class ValidatorAgent:
    def __init__(self, timeout_sec: int = 60):
        self.timeout_sec = timeout_sec

    def _compose_header(self, source_code: str, func_name: str) -> str:
        if "class Solution" in source_code:
            return "from under_test import Solution\n"
        return f"from under_test import {func_name}\n"

    def _run_pytest_cov(self, temp_dir: str) -> subprocess.CompletedProcess:
        # 플러그인 자동 로드 허용(환경에 설치된 pytest-cov 사용)
        env = os.environ.copy()
        env.pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD", None)
        cmd = [
            sys.executable, "-m", "pytest", "-q",
            "--maxfail=1", "--disable-warnings",
            "--cov=under_test", "--cov-branch", "--cov-report=json",
            "test_generated.py"
        ]
        return subprocess.run(cmd, cwd=temp_dir, capture_output=True, text=True,
                              timeout=self.timeout_sec, env=env)

    def _parse_coverage_json(self, coverage_json_path: Path) -> Dict[str, Any]:
        with open(coverage_json_path) as f:
            cov = json.load(f)

        files = cov.get("files", {})
        file_cov = files.get("under_test.py", {})
        summary = file_cov.get("summary", {})

        num_branches = summary.get("num_branches", 0)
        covered_branches = summary.get("covered_branches", 0)
        branch_cov = 100.0 if num_branches == 0 else (covered_branches / max(1, num_branches) * 100.0)

        num_statements = summary.get("num_statements", 0)
        covered_lines = summary.get("covered_lines", 0)
        line_cov = 100.0 if num_statements == 0 else (covered_lines / max(1, num_statements) * 100.0)

        missing_lines = file_cov.get("missing_lines", [])
        missing_branches = file_cov.get("missing_branches", [])
        if missing_branches and isinstance(missing_branches[0], list):
            missing_branches = sorted(list({b[0] for b in missing_branches}))

        return {
            "branch": branch_cov,
            "line": line_cov,
            "missing_lines": missing_lines,
            "missing_branches": missing_branches if isinstance(missing_branches, list) else [],
        }

    def validate_and_measure(self, source_code: str, test_code: str, func_name: str, temp_dir: str = "temp_validation") -> ValidationResult:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        os.makedirs(temp_dir)

        try:
            with open(Path(temp_dir) / "under_test.py", "w", encoding="utf-8") as f:
                f.write(source_code)

            header = self._compose_header(source_code, func_name)
            with open(Path(temp_dir) / "test_generated.py", "w", encoding="utf-8") as f:
                f.write(header + test_code)

            result = self._run_pytest_cov(temp_dir)
            coverage_json_path = Path(temp_dir) / "coverage.json"

            if not coverage_json_path.exists():
                err = (
                    "coverage.json not found.\n"
                    "Hint: Ensure pytest-cov is installed (pip install pytest-cov).\n"
                    f"STDERR:\n{result.stderr}\nSTDOUT:\n{result.stdout}\n"
                )
                return ValidationResult(0.0, 0.0, [], [], error=err)

            parsed = self._parse_coverage_json(coverage_json_path)
            return ValidationResult(
                total_branch_coverage=parsed["branch"],
                total_line_coverage=parsed["line"],
                missing_branches=parsed["missing_branches"],
                missing_lines=parsed["missing_lines"],
            )
        except subprocess.TimeoutExpired:
            return ValidationResult(0.0, 0.0, [], [], error="Pytest execution timed out.")
        finally:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)


# ---------------------------
# 오케스트레이터
# ---------------------------
def run_intelligent_test_generation(program_data: dict,
                                    args,
                                    generator_pipeline,
                                    strategist: StrategistAgent,
                                    target_coverage: float = 85.0,
                                    max_iterations: int = 20,
                                    extra_attempts_limit: int = 5,
                                    iter_log_path: Path = None) -> Dict[str, Any]:
    source_code = program_data['python_solution']
    func_name = program_data['func_name']
    task_num = program_data.get('task_num', -1)

    analyst = AnalystAgent()
    validator = ValidatorAgent(timeout_sec=getattr(args, "timeout", 60))
    strategist.reset()

    analysis_report = analyst.analyze(source_code)
    print(f"분석 완료: {len(analysis_report['branch_locations'])}개 브랜치 발견")

    current_branch_cov = 0.0
    current_line_cov = 0.0
    prev_branch_cov = -1.0
    coverage_details: Dict[str, Any] = None
    generated_tests: List[str] = []

    extra_attempts = 0

    for i in range(max_iterations):
        print(f"\n--- [시도 {i+1}/{max_iterations}] ---")

        all_branches_covered = bool(coverage_details) and not coverage_details.get("missing_branches")
        if current_branch_cov >= target_coverage and all_branches_covered:
            print(f"목표 {target_coverage}% 충족 및 브랜치 해소. 종료.")
            break

        if i > 0 and current_branch_cov >= target_coverage and not all_branches_covered:
            extra_attempts += 1
            print(f"목표 달성이나 미해결 브랜치 존재. 추가 시도 {extra_attempts}/{extra_attempts_limit}")
            if extra_attempts >= extra_attempts_limit:
                print("추가 시도 한도 도달. 종료.")
                break

        if i > 0 and current_branch_cov == prev_branch_cov:
            print("커버리지 향상 없음 → 전략 유지/변경 판단.")

        prev_branch_cov = current_branch_cov

        prompt = strategist.create_prompt(program_data, analysis_report, coverage_details)
        args.num_tests = 1
        new_tests = testgeneration_multirround(args, prompt, system_message, generator_pipeline)
        if not new_tests:
            print("생성 실패. 다음 시도.")
            continue
        raw = new_tests[0]

        test_funcname = f'test_{func_name}_{i}'
        formatted = remove_extra(raw, func_name)
        final_test_code = reformat_case_byrules(formatted, test_funcname)
        generated_tests.append(final_test_code)

        all_tests_code = "\n\n".join(generated_tests)
        vres = validator.validate_and_measure(source_code, all_tests_code, func_name)

        if vres.error:
            print(f"[검증 오류] {vres.error.strip()}")
            # 실패 테스트 제거
            generated_tests.pop()
            # per-iteration 로그 append (로컬 append 유틸 사용)
            if iter_log_path:
                append_jsonl_one({
                    "task_num": task_num,
                    "func_name": func_name,
                    "iteration": i+1,
                    "branch_cov": current_branch_cov,
                    "line_cov": current_line_cov,
                    "error": vres.error
                }, iter_log_path)
            continue

        current_branch_cov = vres.total_branch_coverage
        current_line_cov = vres.total_line_coverage
        coverage_details = {
            "missing_branches": vres.missing_branches,
            "missing_lines": vres.missing_lines
        }

        print(f"누적 Branch: {current_branch_cov:.2f}% | Line: {current_line_cov:.2f}%")
        print(f"미커버 브랜치: {coverage_details['missing_branches']} | 미커버 라인 수: {len(coverage_details['missing_lines'])}")

        # per-iteration 로그 append
        if iter_log_path:
            append_jsonl_one({
                "task_num": task_num,
                "func_name": func_name,
                "iteration": i+1,
                "branch_cov": current_branch_cov,
                "line_cov": current_line_cov,
                "missing_branches": coverage_details['missing_branches'],
                "missing_lines_count": len(coverage_details['missing_lines']),
                "error": ""
            }, iter_log_path)

    print("\n--- 최종 결과 ---")
    print(f"총 {len(generated_tests)}개 테스트 생성.")
    print(f"최종 Branch: {current_branch_cov:.2f}% | Line: {current_line_cov:.2f}%")

    return {
        "task_num": task_num,
        "func_name": func_name,
        "code": source_code,
        "generated_tests": generated_tests,
        "final_branch_coverage": current_branch_cov,
        "final_line_coverage": current_line_cov
    }


# ---------------------------
# 메인
# ---------------------------
if __name__ == '__main__':
    import argparse
    from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='Qwen/CodeQwen1.5-7B-Chat')
    parser.add_argument('--dataset', default='data/leetcode-py.jsonl')
    parser.add_argument('--out_dir', default='orchestrator_results')
    parser.add_argument('--seed', type=int, default=44)
    parser.add_argument('--num_tests', type=int, default=1)
    parser.add_argument('--temperature', type=float, default=0.4)
    parser.add_argument('--max_tokens', type=int, default=512)
    parser.add_argument('--timeout', type=int, default=60)
    parser.add_argument('--target_coverage', type=float, default=85.0)
    parser.add_argument('--max_iterations', type=int, default=20)
    parser.add_argument('--extra_attempts_limit', type=int, default=5)
    parser.add_argument('--system_path', default='prompt/system.txt')
    parser.add_argument('--base_prompt_path', default='prompt/template_base.txt')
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
    model = AutoModelForCausalLM.from_pretrained(
        args.model, token=access_token, torch_dtype="auto",
        trust_remote_code=True, device_map='auto'
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, token=access_token, trust_remote_code=True
    )
    generator_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer)
    print("모델 로딩 완료.")

    # 데이터 로딩
    dataset = read_jsonl(args.dataset)

    # 출력 경로
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 시드·모델 반영 파일명
    tag = f"{args.model.split('/')[-1]}_seed{args.seed}"
    iter_log_path = output_dir / f"iter_logs_{tag}.jsonl"
    results_path = output_dir / f"intelligent_tests_{tag}.jsonl"
    if iter_log_path.exists():
        iter_log_path.unlink()  # 새 실행마다 초기화
    if results_path.exists():
        results_path.unlink()

    # 프롬프트 로딩
    base_prompt_template = open(args.base_prompt_path, encoding="utf-8").read()
    system_message = open(args.system_path, encoding="utf-8").read().format(lang='python')

    # 에이전트
    analyst = AnalystAgent()
    strategist = StrategistAgent(base_prompt_template, analyst, max_failures_per_branch=2)

    # 실행
    all_results = []
    total = len(dataset)
    for i, sample_program in enumerate(dataset, start=1):
        print(f"\n\n==================== 문제 {i}/{total} ({sample_program['func_name']}) 시작 ====================")
        if 'task_num' not in sample_program:
            sample_program['task_num'] = i

        # run
        run_args = argparse.Namespace(
            model=args.model,
            num_tests=args.num_tests,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            seed=args.seed,
        )
        result = run_intelligent_test_generation(
            sample_program, run_args, generator_pipeline, strategist,
            target_coverage=args.target_coverage,
            max_iterations=args.max_iterations,
            extra_attempts_limit=args.extra_attempts_limit,
            iter_log_path=iter_log_path
        )
        all_results.append(result)
        write_jsonl(all_results, results_path)

    # 요약 출력
    try:
        # 최종 라인/브랜치 평균
        lines = [r["final_line_coverage"] for r in all_results]
        branches = [r["final_branch_coverage"] for r in all_results]
        avg_line = float(np.mean(lines)) if lines else 0.0
        avg_branch = float(np.mean(branches)) if branches else 0.0
        print("\n--- 전체 요약 ---")
        print(f"Average Line Coverage: {avg_line/100:.6f}")
        print(f"Average Branch Coverage: {avg_branch/100:.6f}")
    except Exception as e:
        print(f"[WARN] 요약 계산 실패: {e}")

    print("\n모든 작업 완료.")