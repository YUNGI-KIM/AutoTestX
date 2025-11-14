#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, os, json, random, subprocess, re, csv
from pathlib import Path
from statistics import mean

# orchestrator 결과 JSONL의 최종 커버리지 필드
LINE_KEY = "final_line_coverage"
BR_KEY = "final_branch_coverage"

def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def write_jsonl(path: Path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def sample_dataset(full_jsonl: Path, out_jsonl: Path, k: int, seed: int):
    rows = list(read_jsonl(full_jsonl))
    if k >= len(rows):
        out_jsonl.write_text(full_jsonl.read_text(encoding="utf-8"), encoding="utf-8")
        return len(rows)
    rnd = random.Random(seed)
    idx = list(range(len(rows)))
    rnd.shuffle(idx)
    picked = [rows[i] for i in idx[:k]]
    write_jsonl(out_jsonl, picked)
    return k

def run_orchestrator(orchestrator_path: Path, model: str, dataset: Path,
                     out_dir: Path, seed: int, max_iterations: int, target_cov: float,
                     num_tests: int, temperature: float, timeout: int):
    tag = f"{model.split('/')[-1]}_seed{seed}"
    cmd = [
        "python", str(orchestrator_path),
        "--model", model,
        "--dataset", str(dataset),
        "--out_dir", str(out_dir),
        "--seed", str(seed),
        "--num_tests", str(num_tests),
        "--temperature", str(temperature),
        "--timeout", str(timeout),
        "--target_coverage", str(target_cov),
        "--max_iterations", str(max_iterations),
    ]
    env = os.environ.copy()
    env.setdefault("PYTHONHASHSEED", str(seed))
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    subprocess.run(cmd, check=True, env=env)

    results_path = out_dir / f"intelligent_tests_{tag}.jsonl"
    assert results_path.exists(), f"결과 파일 없음: {results_path}"
    rows = list(read_jsonl(results_path))
    # 퍼센트 → 비율(0~1)로 환산
    line_vals = [r.get(LINE_KEY, 0.0)/100.0 for r in rows]
    br_vals = [r.get(BR_KEY, 0.0)/100.0 for r in rows]
    return {
        "seed": seed,
        "avg_line": mean(line_vals) if line_vals else 0.0,
        "avg_branch": mean(br_vals) if br_vals else 0.0,
        "n": len(rows),
        "results_path": str(results_path),
    }

def rank_candidates(stats_list):
    # 1순위: avg_branch, 2순위: avg_line
    return sorted(stats_list, key=lambda x: (x["avg_branch"], x["avg_line"]), reverse=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orchestrator", default="orchestrator2.py")
    ap.add_argument("--model", default="Qwen/CodeQwen1.5-7B-Chat")
    ap.add_argument("--dataset", default="data/leetcode-py.jsonl")
    ap.add_argument("--workdir", default="seed_sweep_work")
    ap.add_argument("--initial_seeds", type=int, default=32)
    ap.add_argument("--subset30", type=int, default=30)
    ap.add_argument("--subset60", type=int, default=60)
    ap.add_argument("--global_sampling_seed", type=int, default=2025)

    # orchestrator 실행 파라미터
    ap.add_argument("--num_tests", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--target_coverage", type=float, default=85.0)
    ap.add_argument("--max_iterations", type=int, default=20)

    args = ap.parse_args()

    orchestrator_path = Path(args.orchestrator)
    model = args.model
    work = Path(args.workdir); work.mkdir(parents=True, exist_ok=True)
    out_dir = work / "runs"; out_dir.mkdir(exist_ok=True)

    full_ds = Path(args.dataset)
    ds30 = work / "subset_30.jsonl"
    ds60 = work / "subset_60.jsonl"

    # 서브셋 생성
    sample_dataset(full_ds, ds30, args.subset30, args.global_sampling_seed)
    sample_dataset(full_ds, ds60, args.subset60, args.global_sampling_seed + 1)

    # 초기 seed 후보 생성
    rnd = random.Random(args.global_sampling_seed + 7)
    seeds = sorted({rnd.randrange(2**31) for _ in range(args.initial_seeds)})

    # 라운드1: 30문제
    r1 = []
    for s in seeds:
        stat = run_orchestrator(orchestrator_path, model, ds30, out_dir, s,
                                args.max_iterations, args.target_coverage,
                                args.num_tests, args.temperature, args.timeout)
        r1.append(stat)
    r1_ranked = rank_candidates(r1)[:8]

    # 라운드2: 60문제
    r2 = []
    for cand in r1_ranked:
        s = cand["seed"]
        stat = run_orchestrator(orchestrator_path, model, ds60, out_dir, s,
                                args.max_iterations, args.target_coverage,
                                args.num_tests, args.temperature, args.timeout)
        r2.append(stat)
    r2_ranked = rank_candidates(r2)[:3]

    # 라운드3: 전체
    r3 = []
    for cand in r2_ranked:
        s = cand["seed"]
        stat = run_orchestrator(orchestrator_path, model, full_ds, out_dir, s,
                                args.max_iterations, args.target_coverage,
                                args.num_tests, args.temperature, args.timeout)
        r3.append(stat)
    r3_ranked = rank_candidates(r3)

    # 결과 저장
    def dump_csv(path: Path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["round","seed","avg_branch","avg_line","n","results_path"])
            for r in rows:
                w.writerow([path.stem, r["seed"], f"{r['avg_branch']:.6f}", f"{r['avg_line']:.6f}", r["n"], r["results_path"]])

    dump_csv(work / "round1_top.csv", r1_ranked)
    dump_csv(work / "round2_top.csv", r2_ranked)
    dump_csv(work / "round3_final.csv", r3_ranked)

    best = r3_ranked[0]
    print("\n==== 최종 선택 seed ====")
    print(f"seed={best['seed']} | avg_branch={best['avg_branch']:.6f} | avg_line={best['avg_line']:.6f} | n={best['n']}")
    print(f"results: {best['results_path']}")

if __name__ == "__main__":
    main()