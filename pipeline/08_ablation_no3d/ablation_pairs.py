"""
3D ablation, step 2: list the (true, predicted) pairs from the ablation runs that the judges have NOT scored yet.

    python ablation_pairs.py            # reads scored_all.csv + diagnoses_2k_*@*.csv in FOLDER
Output: ablation_pairs_to_judge.csv  -> judge it like the v2 file:
    python judge_2k.py --job pairs --judge phi4-14b --pairs_file ablation_pairs_to_judge.csv
"""
import csv, glob

FOLDER = "."

def main():
    csv.field_size_limit(10**9)
    judged = set()
    for r in csv.DictReader(open(f"{FOLDER}/scored_all.csv", encoding="utf-8")):
        judged |= {(r["diagnosis"], r[f"dx{k}"]) for k in (1, 2, 3) if r[f"dx{k}"]}
    new, n_ans = set(), 0
    for p in sorted(glob.glob(f"{FOLDER}/diagnoses_2k_*@*.csv")):           # ablation files only (name has @)
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r["ok"] != "True": continue
            n_ans += 1
            new |= {(r["diagnosis"], r[f"dx{k}"]) for k in (1, 2, 3) if r[f"dx{k}"] and (r["diagnosis"], r[f"dx{k}"]) not in judged}
    with open(f"{FOLDER}/ablation_pairs_to_judge.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["true", "pred"]); w.writerows(sorted(new))
    print(f"{n_ans} ablation answers | {len(new)} new pairs to judge -> {FOLDER}/ablation_pairs_to_judge.csv")

if __name__ == "__main__":
    main()
