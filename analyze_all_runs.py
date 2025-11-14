#!/usr/bin/env python3
import pandas as pd
import glob
import os

# Find all metrics files
metric_files = sorted(glob.glob('runs/*/metrics.csv'))

print("="*70)
print("All Metrics Files Analysis")
print("="*70)

runs_summary = []

for file_path in metric_files:
    run_name = os.path.dirname(file_path).split('/')[-1]
    file_size = os.path.getsize(file_path)
    
    try:
        df = pd.read_csv(file_path)
        num_rows = len(df)
        num_funcs = df['func_name'].nunique()
        
        runs_summary.append({
            'run_name': run_name,
            'file_size': file_size,
            'num_rows': num_rows,
            'num_functions': num_funcs,
            'file_path': file_path
        })
        
        print(f"\n{run_name}:")
        print(f"  Size: {file_size:,} bytes")
        print(f"  Rows: {num_rows}")
        print(f"  Functions: {num_funcs}")
        
    except Exception as e:
        print(f"\n{run_name}: ERROR - {e}")

# Sort by number of functions (most complete)
runs_summary.sort(key=lambda x: x['num_functions'], reverse=True)

print("\n" + "="*70)
print("Runs Ranked by Completeness")
print("="*70)

for i, run in enumerate(runs_summary[:5], 1):
    print(f"{i}. {run['run_name']}: {run['num_functions']} functions, {run['num_rows']} rows")

# Use the most complete run
best_run = runs_summary[0]
print("\n" + "="*70)
print(f"Using Most Complete Run: {best_run['run_name']}")
print("="*70)

df = pd.read_csv(best_run['file_path'])

# Calculate metrics
results = []

for func_name in df['func_name'].unique():
    func_data = df[df['func_name'] == func_name].sort_values('iter')
    
    # Coverage @1
    if len(func_data) >= 1:
        first_iter = func_data.iloc[0]
        line_cov_1 = first_iter['line_cov'] * 100
        branch_cov_1 = first_iter['branch_cov'] * 100
    else:
        line_cov_1 = 0
        branch_cov_1 = 0
    
    # Coverage @5
    if len(func_data) >= 5:
        fifth_iter = func_data.iloc[4]
        line_cov_5 = fifth_iter['line_cov'] * 100
        branch_cov_5 = fifth_iter['branch_cov'] * 100
    elif len(func_data) > 0:
        last_iter = func_data.iloc[-1]
        line_cov_5 = last_iter['line_cov'] * 100
        branch_cov_5 = last_iter['branch_cov'] * 100
    else:
        line_cov_5 = 0
        branch_cov_5 = 0
    
    # Final coverage
    if len(func_data) > 0:
        last_iter = func_data.iloc[-1]
        line_cov_final = last_iter['line_cov'] * 100
        branch_cov_final = last_iter['branch_cov'] * 100
        total_iters = len(func_data)
    else:
        line_cov_final = 0
        branch_cov_final = 0
        total_iters = 0
    
    results.append({
        'func_name': func_name,
        'line_cov_1': line_cov_1,
        'branch_cov_1': branch_cov_1,
        'line_cov_5': line_cov_5,
        'branch_cov_5': branch_cov_5,
        'line_cov_final': line_cov_final,
        'branch_cov_final': branch_cov_final,
        'total_iterations': total_iters
    })

results_df = pd.DataFrame(results)

print(f"\nTotal Programs: {len(results_df)}")
print()

import numpy as np

line_1 = results_df['line_cov_1'].values
line_5 = results_df['line_cov_5'].values
branch_1 = results_df['branch_cov_1'].values
branch_5 = results_df['branch_cov_5'].values
line_final = results_df['line_cov_final'].values
branch_final = results_df['branch_cov_final'].values

print("="*70)
print("AutoTestX Coverage Metrics (Best Run)")
print("="*70)
print()

print(f"Line Coverage @1:        {np.mean(line_1):.2f}% (±{np.std(line_1, ddof=1):.2f}%)")
print(f"Line Coverage @5:        {np.mean(line_5):.2f}% (±{np.std(line_5, ddof=1):.2f}%)")
print(f"Branch Coverage @1:      {np.mean(branch_1):.2f}% (±{np.std(branch_1, ddof=1):.2f}%)")
print(f"Branch Coverage @5:      {np.mean(branch_5):.2f}% (±{np.std(branch_5, ddof=1):.2f}%)")
print(f"Overall Line Coverage:   {np.mean(line_final):.2f}% (±{np.std(line_final, ddof=1):.2f}%)")
print(f"Overall Branch Coverage: {np.mean(branch_final):.2f}% (±{np.std(branch_final, ddof=1):.2f}%)")
print()

# Success rate
success_count = sum(results_df['branch_cov_final'] >= 85.0)
success_rate = success_count / len(results_df) * 100
print(f"Programs reaching ≥85% branch coverage: {success_count}/{len(results_df)} ({success_rate:.2f}%)")

perfect_branch = sum(results_df['branch_cov_final'] >= 99.9)
print(f"Perfect branch coverage (100%): {perfect_branch}/{len(results_df)} ({perfect_branch/len(results_df)*100:.2f}%)")

print()
print("="*70)
print("Comparison with Table 2 (Paper)")
print("="*70)

paper_data = {
    'Line Coverage @1': 90.54,
    'Line Coverage @5': 96.16,
    'Branch Coverage @1': 79.83,
    'Branch Coverage @5': 90.13,
    'Overall Line Coverage': 97.33,
    'Overall Branch Coverage': 92.66
}

calculated = {
    'Line Coverage @1': np.mean(line_1),
    'Line Coverage @5': np.mean(line_5),
    'Branch Coverage @1': np.mean(branch_1),
    'Branch Coverage @5': np.mean(branch_5),
    'Overall Line Coverage': np.mean(line_final),
    'Overall Branch Coverage': np.mean(branch_final)
}

print(f"\n{'Metric':<30} {'Calculated':<12} {'Paper':<12} {'Diff':<12}")
print("-" * 70)
for metric in paper_data.keys():
    calc_val = calculated[metric]
    paper_val = paper_data[metric]
    diff = calc_val - paper_val
    match = "✓" if abs(diff) < 2 else ""
    print(f"{metric:<30} {calc_val:>10.2f}%  {paper_val:>10.2f}%  {diff:>+10.2f}%p {match}")

# Check if this matches paper better
score = sum(abs(calculated[m] - paper_data[m]) for m in paper_data)
print(f"\nTotal absolute difference: {score:.2f}%p")

# Save results
results_df.to_csv('/tmp/best_run_metrics.csv', index=False)
print(f"\nResults saved to: /tmp/best_run_metrics.csv")
print(f"Source: {best_run['file_path']}")