# statistics.py
import json
import numpy as np
from scipy import stats

# 결과 로드
results = []
with open('orchestrator_results/intelligent_tests_CodeQwen1.5-7B-Chat-1.jsonl') as f:
    for line in f:
        results.append(json.loads(line))

# 메트릭별 데이터 수집이 필요합니다
# 문제: 현재 결과 파일에 Line Coverage @5, Branch Coverage @5 등이 없음!

print("현재 저장된 데이터 키:")
print(results[0].keys())