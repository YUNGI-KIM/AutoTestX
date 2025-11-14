import os
import ast
import json
import subprocess
import shutil
from pathlib import Path

# --- 기존 유틸리티 함수 임포트 ---
# 사용자의 기존 코드에 있는 함수를 그대로 사용합니다.
from data_utils import read_jsonl, write_jsonl
# format.py 에 있는 함수들을 호출한다고 가정합니다.
from format_ import reformat_case_byrules, remove_extra

# --------------------------------------------------------------------------
# testgeneration_multirround 함수를 이 파일로 가져와 수정합니다.
# --------------------------------------------------------------------------

# models do not support system message
models_nosys=['google/gemma-1.1-7b-it',
              'bigcode/starcoder2-15b-instruct-v0.1',
              'mistralai/Mistral-7B-Instruct-v0.3']

def testgeneration_multirround(args, prompt, system_message, generator):
    """
    Generate test cases with multi-round conversation.
    This version is modified to accept a 'generator' pipeline as an argument.
    """
    template_append="Generate another test method for the function under test. Your answer must be different from previously-generated test cases, and should cover different statements and branches."
    generated_tests=[]

    # 모델이 시스템 메시지를 지원하는지 확인합니다.
    model_name = getattr(args, 'model', '')
    if model_name in models_nosys:
        messages=[{"role": "user", "content": system_message+prompt}]
    else:
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
        ]

    for i in range(args.num_tests):
        # 전역 변수 대신 인자로 받은 generator를 사용합니다.
        chat_prompt = generator.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        outputs = generator(chat_prompt, 
                            max_new_tokens=args.max_tokens, 
                            temperature=args.temperature, 
                            return_full_text=False)
        
        generated_test = outputs[0]['generated_text']
        # print(generated_test) # 디버깅 시 활성화

        messages.append({"role": "assistant", "content": generated_test})
        messages.append({"role": "user", "content": template_append})
        
        generated_tests.append(generated_test)
    return generated_tests


# --------------------------------------------------------------------------
# 1. 분석가 에이전트 (AnalystAgent) 🕵️
# --------------------------------------------------------------------------
class AnalystAgent:
    """
    소스 코드를 정적으로 분석하여 테스트 전략 수립에 필요한 정보를 추출합니다.
    """
    def analyze(self, source_code: str):
        """
        AST(추상 구문 트리)를 사용하여 코드의 모든 분기문(if, for 등)의 위치를 찾습니다.
        """
        tree = ast.parse(source_code)
        branches = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.For, ast.While)):
                condition = ast.unparse(node.test).strip() if hasattr(node, 'test') else 'loop'
                branches[node.lineno] = condition
        
        report = {
            "full_code": source_code,
            "branch_locations": branches # {lineno: condition_string}
        }
        return report

    def get_condition_at_line(self, analysis_report, line_number):
        """특정 라인 번호의 조건문을 텍스트로 반환합니다."""
        return analysis_report["branch_locations"].get(line_number)

# --------------------------------------------------------------------------
# 2. 전략가 에이전트 (StrategistAgent) ♟️
# --------------------------------------------------------------------------
class StrategistAgent:
    """
    분석 리포트와 현재 커버리지 상태를 바탕으로 다음 테스트를 계획합니다.
    """
    MAX_FAILURES_PER_BRANCH = 2 # 동일 브랜치 최대 실패 허용 횟수

    def __init__(self, base_prompt_template: str, analyst: AnalystAgent):
        self.base_prompt_template = base_prompt_template
        self.analyst = analyst
        self.branch_failure_count = {} # 브랜치별 실패 횟수 추적

    def create_prompt(self, program_data: dict, analysis_report: dict, coverage_details: dict = None):
        """
        기본 프롬프트에 커버되지 않은 브랜치를 타겟하는 '추가 요구사항'을 영어로 덧붙입니다.
        """
        base_prompt = self.base_prompt_template.format(
            lang='python', 
            program=program_data['python_solution'], 
            description=program_data['description'], 
            func_name=program_data['func_name']
        )

        if coverage_details and coverage_details.get("missing_branches"):
            missing_branches = set(coverage_details["missing_branches"])
            
            target_branch = None
            for branch_line in sorted(list(missing_branches)):
                failures = self.branch_failure_count.get(branch_line, 0)
                if failures < self.MAX_FAILURES_PER_BRANCH:
                    target_branch = branch_line
                    break
            
            if target_branch:
                # 이 브랜치를 타겟으로 시도하므로 실패 횟수를 1 증가시킵니다.
                self.branch_failure_count[target_branch] = self.branch_failure_count.get(target_branch, 0) + 1
                
                condition = self.analyst.get_condition_at_line(analysis_report, target_branch)
                
                additional_instruction = (
                    f"\n\nIMPORTANT ADDITIONAL TASK:\n"
                    f"Focus on generating a test case that specifically covers the logic "
                    f"within the conditional branch starting on line {target_branch}. "
                )
                if condition:
                     additional_instruction += (
                         f"To do this, ensure the inputs you provide make the condition '{condition}' true."
                     )

                print(f"[Strategist] 다음 목표: {target_branch}번 라인 (시도: {self.branch_failure_count[target_branch]}/{self.MAX_FAILURES_PER_BRANCH}), 조건: {condition}")
                return base_prompt + additional_instruction

        print("[Strategist] 공략 가능한 브랜치가 없거나 모두 실패. 기본 프롬프트로 새로운 시도.")
        return base_prompt

    def reset(self):
        """새로운 문제에 대해 에이전트 상태를 초기화합니다."""
        self.branch_failure_count.clear()

# --------------------------------------------------------------------------
# 3. 검증 에이전트 (ValidatorAgent) 🤖
# --------------------------------------------------------------------------
class ValidatorAgent:
    """
    생성된 테스트를 실행하고, 상세한 커버리지 결과를 분석하여 피드백을 제공합니다.
    """
    def validate_and_measure(self, source_code: str, test_code: str, temp_dir: str = "temp_validation"):
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        os.makedirs(temp_dir)

        try:
            with open(Path(temp_dir) / "under_test.py", "w") as f:
                f.write(source_code)
            
            with open(Path(temp_dir) / "test_generated.py", "w") as f:
                full_test_code = "from under_test import Solution\n" + test_code
                f.write(full_test_code)

            command = [
                "pytest", "--cov=under_test", "--cov-branch", "--cov-report=json", "test_generated.py"
            ]
            # --- 수정된 부분 1 시작 ---
            # subprocess의 결과를 변수에 저장하여 에러 발생 시 상세 내용을 확인할 수 있도록 수정
            result = subprocess.run(command, cwd=temp_dir, capture_output=True, text=True, timeout=10)
            # --- 수정된 부분 1 끝 ---

            coverage_json_path = Path(temp_dir) / "coverage.json"
            if not coverage_json_path.exists():
                # --- 수정된 부분 2 시작 ---
                # Pytest가 실패한 경우, 상세한 에러 메시지를 포함하여 리포트
                error_message = f"coverage.json not found. Pytest stderr:\n---\n{result.stderr}\n---"
                return {"error": error_message, "total_branch_coverage": 0, "missing_branches": []}
                # --- 수정된 부분 2 끝 ---

            with open(coverage_json_path) as f:
                cov_data = json.load(f)

            totals = cov_data.get("totals", {})
            num_branches = totals.get("num_branches", 0)
            covered_branches = totals.get("covered_branches", 0)
            
            missing_branches_data = cov_data.get("files", {}).get("under_test.py", {}).get("missing_branches", [])
            missing_branches = [item[0] for item in missing_branches_data] 

            branch_coverage = (covered_branches / num_branches * 100) if num_branches > 0 else 100.0

            return {
                "total_branch_coverage": branch_coverage,
                "missing_branches": sorted(list(set(missing_branches)))
            }
        except subprocess.TimeoutExpired:
            return {"error": "Pytest execution timed out.", "total_branch_coverage": 0, "missing_branches": []}
        finally:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)


# --------------------------------------------------------------------------
# 4. 전체 워크플로우 (Orchestrator) 🧑‍💻
# --------------------------------------------------------------------------
def run_intelligent_test_generation(program_data, args, generator_pipeline, strategist):
    """
    하나의 프로그램에 대해 목표 커버리지를 달성하기 위한 자동화 루프를 실행합니다.
    """
    TARGET_COVERAGE = 85.0
    MAX_ITERATIONS = 20
    
    source_code = program_data['python_solution']
    func_name = program_data['func_name']

    analyst = AnalystAgent()
    validator = ValidatorAgent()
    strategist.reset() # 새 문제 시작 전 전략가 상태 초기화

    analysis_report = analyst.analyze(source_code)
    print(f"분석 완료: {len(analysis_report['branch_locations'])}개의 브랜치 발견 - {analysis_report['branch_locations']}")

    current_coverage = 0.0
    previous_coverage = -1.0
    coverage_details = None
    generated_tests = []

    # --- 수정된 부분 3 시작 ---
    # 목표 달성 후 추가 시도를 위한 카운터 및 제한 설정
    extra_attempts = 0
    EXTRA_ATTEMPTS_LIMIT = 5
    # --- 수정된 부분 3 끝 ---

    for i in range(MAX_ITERATIONS):
        print(f"\n--- [시도 {i+1}/{MAX_ITERATIONS}] ---")
        
        # --- 수정된 부분 4 시작 ---
        # 루프 종료 조건: 목표 커버리지를 넘고, 동시에 커버되지 않은 브랜치가 없어야 함
        all_branches_covered = coverage_details and not coverage_details.get("missing_branches")

        if current_coverage >= TARGET_COVERAGE and all_branches_covered:
            print(f"목표 커버리지({TARGET_COVERAGE}%) 달성 및 모든 브랜치 커버 완료! 루프를 종료합니다.")
            break
        
        # 목표는 달성했지만 아직 커버할 브랜치가 남았을 경우, 추가 시도 횟수를 확인
        if i > 0 and current_coverage >= TARGET_COVERAGE:
            extra_attempts += 1
            print(f"목표 커버리지({TARGET_COVERAGE}%)는 달성했지만, 남은 브랜치 공략을 계속합니다... (추가 시도 {extra_attempts}/{EXTRA_ATTEMPTS_LIMIT})")
            if extra_attempts >= EXTRA_ATTEMPTS_LIMIT:
                print(f"추가 시도 횟수({EXTRA_ATTEMPTS_LIMIT}회)를 모두 소진하여 루프를 종료합니다.")
                break
        # --- 수정된 부분 4 끝 ---

        # 커버리지가 오르지 않았다면, 이전 시도는 실패한 것으로 간주 (단, 첫 시도는 제외)
        if i > 0 and current_coverage == previous_coverage:
            print("커버리지 향상 없음. 이전 시도는 실패로 기록됩니다.")
        
        previous_coverage = current_coverage

        prompt = strategist.create_prompt(program_data, analysis_report, coverage_details)

        args.num_tests = 1 
        new_test_raw_list = testgeneration_multirround(args, prompt, system_message, generator_pipeline)
        if not new_test_raw_list:
            print("테스트 생성 실패, 다음 시도로 넘어갑니다.")
            continue
        new_test_raw = new_test_raw_list[0]

        test_funcname = f'test_{func_name}_{i}'
        formatted_test = remove_extra(new_test_raw, func_name)
        final_test_code = reformat_case_byrules(formatted_test, test_funcname)
        
        generated_tests.append(final_test_code)
        
        all_tests_code = "\n\n".join(generated_tests)
        validation_result = validator.validate_and_measure(source_code, all_tests_code)

        if "error" in validation_result:
            print(f"검증 오류: {validation_result['error']}")
            # 검증 오류가 발생한 테스트는 결과에 포함하지 않고 다음 시도로 넘어갑니다.
            generated_tests.pop()
            continue
            
        current_coverage = validation_result["total_branch_coverage"]
        coverage_details = validation_result
        
        print(f"테스트 실행 완료. 현재 누적 브랜치 커버리지: {current_coverage:.2f}%")
        print(f"커버되지 않은 브랜치 라인: {coverage_details['missing_branches']}")

    print("\n--- 최종 결과 ---")
    print(f"총 {len(generated_tests)}개의 테스트 생성 완료.")
    print(f"최종 브랜치 커버리지: {current_coverage:.2f}%")
    
    return {
        "task_num": program_data['task_num'],
        "func_name": program_data['func_name'],
        "code": source_code,
        "generated_tests": generated_tests,
        "final_branch_coverage": current_coverage
    }


if __name__ == '__main__':
    from argparse import Namespace
    from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
    import torch

    args = Namespace(
        model='Qwen/CodeQwen1.5-7B-Chat',
        num_tests=1,
        temperature=0.4,
        max_tokens=512
    )
    
    print("모델 로딩 중...")
    access_token = os.getenv("HUGGINGFACE_TOKEN")
    model = AutoModelForCausalLM.from_pretrained(args.model, token=access_token, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map='auto')
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=access_token, trust_remote_code=True)
    generator_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer)
    print("모델 로딩 완료.")

    dataset = read_jsonl('data/leetcode-py.jsonl')
    
    output_dir = Path('orchestrator_results')
    output_dir.mkdir(exist_ok=True)
    
    # 에이전트들을 main 스코프에서 한 번만 생성하여 재사용
    base_prompt_template = open('prompt/template_base.txt').read()
    system_message = open('prompt/system.txt').read().format(lang='python')
    analyst = AnalystAgent()
    strategist = StrategistAgent(base_prompt_template, analyst)

    all_results = []
    for i, sample_program in enumerate(dataset):
        print(f"\n\n{'='*20} 문제 {i+1}/{len(dataset)} ({sample_program['func_name']}) 테스트 생성 시작 {'='*20}")
        result = run_intelligent_test_generation(sample_program, args, generator_pipeline, strategist)
        all_results.append(result)
        write_jsonl(all_results, output_dir / f"intelligent_tests_{args.model.split('/')[-1]}.jsonl")

    print("\n모든 작업이 완료되었습니다.")
