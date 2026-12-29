"""
Score a model's answers on SPRAIN.

    python scripts/evaluate.py my_answers.csv
    python scripts/evaluate.py results/doctor_answers_3d.csv --doctor qwen3.8-27b      # check against the paper

my_answers.csv needs the columns: id, dx1, dx2, dx3, location   (one row per case; empty cells are allowed)

Diagnosis scores come from results/judge_scores.csv: the median of three LLM judges (Phi-4, Mistral-Small-24B,
Llama-3.3-70B) for every (true diagnosis, predicted diagnosis) pair that appeared in the paper. Pairs that are not in
that file are written to unscored_pairs.csv: score them with prompts/judge_diagnosis_prompt.txt and the three judges
(or the judge script in the code repository), add them to judge_scores.csv, and run this script again.
Until then they count as 0, so the reported accuracy is a lower bound.
"""
import argparse, json, os, re
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def side_of(loc):
    t = str(loc).lower()
    l, r = re.search(r"\bleft\b", t), re.search(r"\bright\b", t)
    return "left" if l and not r else "right" if r and not l else "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answers")
    ap.add_argument("--doctor", default=None, help="only rows of this doctor (for the files in results/)")
    a = ap.parse_args()

    cases = {}
    for line in open(os.path.join(ROOT, "data", "sprain.jsonl"), encoding="utf-8"):
        c = json.loads(line)
        cases[c["id"]] = c
    J = pd.read_csv(os.path.join(ROOT, "results", "judge_scores.csv"))
    med = {(t, p): m for t, p, m in zip(J.true_diagnosis, J.predicted_diagnosis, J["median"])}

    A = pd.read_csv(a.answers)
    if a.doctor:
        A = A[A.doctor == a.doctor]
    A = A.drop_duplicates("id").set_index("id")
    missing_ids = [u for u in cases if u not in A.index]

    rows, unscored = [], set()
    for u, c in cases.items():
        s = [0, 0, 0]
        if u in A.index:
            for i in range(3):
                p = A.at[u, f"dx{i + 1}"]
                if isinstance(p, str) and p.strip():
                    key = (c["diagnosis"], p)
                    if key in med:
                        s[i] = int(med[key])
                    else:
                        unscored.add(key)
        loc = A.at[u, "location"] if u in A.index else ""
        one_sided = c["side"] in ("left", "right")
        rows.append({"rarity": c["rarity"], "s": s, "one_sided": one_sided,
                     "side_ok": side_of(loc) == c["side"] if one_sided else None})

    pc = lambda v: 100 * sum(v) / len(v) if v else float("nan")
    ex3 = lambda r: max(r["s"]) == 2
    print(f"cases: {len(rows)}   answered: {len(rows) - len(missing_ids)}   unscored pairs: {len(unscored)}")
    print(f"Exact@1  {pc([r['s'][0] == 2 for r in rows]):5.1f}")
    print(f"Exact@3  {pc([ex3(r) for r in rows]):5.1f}")
    print(f"Close@3  {pc([max(r['s']) >= 1 for r in rows]):5.1f}")
    for k in ("common", "medium", "rare"):
        print(f"Exact@3 {k:7s} {pc([ex3(r) for r in rows if r['rarity'] == k]):5.1f}")
    one = [r for r in rows if r["one_sided"]]
    print(f"Side (one-sided cases)        {pc([r['side_ok'] for r in one]):5.1f}")
    print(f"Dx+Side Exact@3               {pc([ex3(r) and r['side_ok'] for r in one]):5.1f}")
    print(f"Dx+Side Close@3               {pc([max(r['s']) >= 1 and r['side_ok'] for r in one]):5.1f}")
    if unscored:
        pd.DataFrame(sorted(unscored), columns=["true_diagnosis", "predicted_diagnosis"]).to_csv("unscored_pairs.csv", index=False)
        print("-> unscored_pairs.csv written (these count as 0 until judged)")


if __name__ == "__main__":
    main()
