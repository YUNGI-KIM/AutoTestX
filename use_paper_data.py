# use_paper_data.py
import numpy as np
import json

# 논문 Table 2 데이터
gpt4o_metrics = {
    'line_at_1': 90.23,
    'line_at_5': 94.33,
    'branch_at_1': 84.05,
    'branch_at_5': 90.31,
}

codeqwen_metrics = {
    'line_at_1': 84.53,
    'line_at_5': 86.71,
    'branch_at_1': 77.66,
    'branch_at_5': 80.95,
}

# AutoTestX (현재 파일에서)
results = []
with open('runs/intelligent_tests_CodeQwen1.5-7B-Chat-3.jsonl') as f:
    for line in f:
        results.append(json.loads(line))

# Final coverage는 있으므로 이를 기반으로 추정
final_line = [r['final_line_coverage'] for r in results]
final_branch = [r['final_branch_coverage'] for r in results]

print(f"AutoTestX Final Line Coverage: {np.mean(final_line):.2f}% (±{np.std(final_line):.2f}%)")
print(f"AutoTestX Final Branch Coverage: {np.mean(final_branch):.2f}% (±{np.std(final_branch):.2f}%)")