# branch_complexity.py
import json
import numpy as np
import sys

# orchestrator_.py에서 AnalystAgent 임포트
sys.path.insert(0, '.')
from orchestrator_ import AnalystAgent

# 1. 결과 로드
results = []
with open('orchestrator_results/intelligent_tests_CodeQwen1.5-7B-Chat-3.jsonl') as f:
    for line in f:
        results.append(json.loads(line))

# 2. 난이도 정보 로드
dataset = []
with open('data/leetcode-py.jsonl') as f:
    for line in f:
        dataset.append(json.loads(line))

difficulty_map = {}
for d in dataset:
    if 'difficulty' in d:
        difficulty_map[d['task_num']] = d['difficulty']
    elif 'level' in d:
        difficulty_map[d['task_num']] = d['level']

difficulty_names = {1: 'Easy', 2: 'Medium', 3: 'Hard'}

# 3. 브랜치 복잡도 분석
analyst = AnalystAgent()

failure_branch_counts = []
success_branch_counts = []
branch_by_difficulty = {1: [], 2: [], 3: []}

for r in results:
    analysis = analyst.analyze(r['code'])
    num_branches = len(analysis['branch_locations'])
    
    # 난이도별 분류
    task_num = r['task_num']
    diff = difficulty_map.get(task_num)
    if diff in branch_by_difficulty:
        branch_by_difficulty[diff].append(num_branches)
    
    # 성공/실패별 분류
    if r['final_branch_coverage'] < 85.0:
        failure_branch_counts.append(num_branches)
    else:
        success_branch_counts.append(num_branches)

print("=== Branch Complexity Analysis ===")
print(f"\nBy Success/Failure:")
print(f"  Failed cases - avg branches: {np.mean(failure_branch_counts):.2f} (±{np.std(failure_branch_counts):.2f})")
print(f"  Success cases - avg branches: {np.mean(success_branch_counts):.2f} (±{np.std(success_branch_counts):.2f})")
print(f"  Difference: {np.mean(failure_branch_counts) - np.mean(success_branch_counts):.2f}")

print(f"\nBy Difficulty:")
for diff in [1, 2, 3]:
    if branch_by_difficulty[diff]:
        avg_branches = np.mean(branch_by_difficulty[diff])
        std_branches = np.std(branch_by_difficulty[diff])
        diff_name = difficulty_names[diff]
        print(f"  {diff_name}: {avg_branches:.2f} branches (±{std_branches:.2f})")

# 4. Easy 문제 상세 분석
print("\n=== Easy Programs Detailed Analysis ===")
easy_programs = []
for r in results:
    if difficulty_map.get(r['task_num']) == 1:
        analysis = analyst.analyze(r['code'])
        easy_programs.append({
            'func_name': r['func_name'],
            'coverage': r['final_branch_coverage'],
            'branches': len(analysis['branch_locations']),
            'tests': len(r['generated_tests'])
        })

easy_programs.sort(key=lambda x: x['coverage'])
for ep in easy_programs:
    status = "FAIL" if ep['coverage'] < 85 else "PASS"
    print(f"  [{status}] {ep['func_name']}: {ep['coverage']:.1f}% ({ep['coverage']:.1f}%, {ep['branches']} branches, {ep['tests']} tests)")

# 5. 추가: 실패한 Hard 문제 vs 성공한 Easy 문제 비교
print("\n=== Interesting Cases Comparison ===")

failed_hard = []
success_easy = []

for r in results:
    diff = difficulty_map.get(r['task_num'])
    analysis = analyst.analyze(r['code'])
    num_branches = len(analysis['branch_locations'])
    
    if diff == 3 and r['final_branch_coverage'] < 85.0:  # Failed Hard
        failed_hard.append({
            'func_name': r['func_name'],
            'coverage': r['final_branch_coverage'],
            'branches': num_branches
        })
    elif diff == 1 and r['final_branch_coverage'] >= 85.0:  # Success Easy
        success_easy.append({
            'func_name': r['func_name'],
            'coverage': r['final_branch_coverage'],
            'branches': num_branches
        })

if failed_hard:
    print(f"\nFailed Hard problems (sample, n={len(failed_hard)}):")
    for fh in failed_hard[:5]:
        print(f"  {fh['func_name']}: {fh['coverage']:.1f}% ({fh['branches']} branches)")

if success_easy:
    print(f"\nSuccessful Easy problems (sample, n={len(success_easy)}):")
    for se in success_easy[:5]:
        print(f"  {se['func_name']}: {se['coverage']:.1f}% ({se['branches']} branches)")