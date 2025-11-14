# failure.py 수정 또는 추가 스크립트

import json
import numpy as np

results = []
with open('orchestrator_results/intelligent_tests_CodeQwen1.5-7B-Chat-1.jsonl') as f:
    for line in f:
        results.append(json.loads(line))

failures = []
successes = []

for r in results:
    data = {
        'task_num': r['task_num'],
        'func_name': r['func_name'],
        'coverage': r['final_branch_coverage'],
        'num_tests': len(r['generated_tests'])
    }
    
    if r['final_branch_coverage'] < 85.0:
        failures.append(data)
    else:
        successes.append(data)

print(f"=== Failure Analysis ===")
print(f"Total: {len(results)}, Failed: {len(failures)} ({len(failures)/len(results)*100:.2f}%)")

# 실패 케이스의 커버리지 분포
failure_coverages = [f['coverage'] for f in failures]
print(f"\nFailure coverage distribution:")
print(f"  Mean: {np.mean(failure_coverages):.2f}%")
print(f"  Median: {np.median(failure_coverages):.2f}%")
print(f"  Min: {np.min(failure_coverages):.2f}%")
print(f"  Max: {np.max(failure_coverages):.2f}%")

# 실패 케이스의 테스트 수 분포
failure_test_counts = [f['num_tests'] for f in failures]
success_test_counts = [s['num_tests'] for s in successes]
print(f"\nTest count comparison:")
print(f"  Failed cases: {np.mean(failure_test_counts):.2f} tests (avg)")
print(f"  Success cases: {np.mean(success_test_counts):.2f} tests (avg)")

# 상위 10개 최악의 케이스
print(f"\nTop 10 worst cases:")
failures_sorted = sorted(failures, key=lambda x: x['coverage'])
for i, f in enumerate(failures_sorted[:10], 1):
    print(f"  {i}. {f['func_name']}: {f['coverage']:.2f}% ({f['num_tests']} tests)")