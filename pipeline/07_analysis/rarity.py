"""
ONE script: label each case common / medium / rare and give each doctor's accuracy per group.

Input : scored_all.csv  (5 doctors x 1925 cases, with the 3 judges' median scores s1-s3)
Output: case_rarity.csv        one row per case: diagnosis, rarity, number of similar cases, examples
        results_by_rarity.csv  each doctor x group: exact / close, top-1 / top-3

Rule: two TRUE diagnoses are "similar" if they are in the same body region and share at least half of their
meaningful words (abbreviations expanded, e.g. ACL -> anterior cruciate ligament).
      common = 5 or more similar cases, medium = 1-4, rare = 0

    python rarity.py scored_all.csv
"""
import csv, re, sys, collections as C

ABBR = {"acl": "anterior cruciate ligament", "pcl": "posterior cruciate ligament", "mcl": "medial collateral ligament",
        "lcl": "lateral collateral ligament", "ucl": "ulnar collateral ligament", "tfcc": "triangular fibrocartilage complex",
        "ocd": "osteochondritis dissecans", "ac": "acromioclavicular", "sc": "sternoclavicular", "atfl": "anterior talofibular ligament",
        "fai": "femoroacetabular impingement", "slap": "superior labrum anterior posterior", "mtp": "metatarsophalangeal",
        "pip": "proximal interphalangeal", "dip": "distal interphalangeal", "cmc": "carpometacarpal", "druj": "distal radioulnar joint",
        "aiis": "anterior inferior iliac spine", "asis": "anterior superior iliac spine", "ecu": "extensor carpi ulnaris"}
FILLER = set("""the a an of and or with without in on at to from by for after during due left right bilateral acute chronic
partial complete isolated traumatic recurrent possible likely suspected grade type case cases series athlete athletes player
players patient patients young old treated presenting causing caused following associated secondary""".split())
STEM = ("itis", "osis", "ies", "es", "s", "al", "ar", "ed", "ing")

def words(t):
    t = re.sub(r"\([^)]*\)", " ", t.lower()); out = set()
    for w in re.findall(r"[a-z]+", t):
        for x in (ABBR[w].split() if w in ABBR else [w]):
            if x in FILLER or len(x) <= 2: continue
            for s in STEM:
                if x.endswith(s) and len(x) - len(s) >= 4: x = x[: -len(s)]; break
            out.add(x)
    return out

def similar(a, b): return len(a & b) / len(a | b) >= 0.5 if a and b else False

def main():
    scored = sys.argv[1]
    csv.field_size_limit(10**9)
    rows = list(csv.DictReader(open(scored, encoding="utf-8")))
    case = {}
    for r in rows: case.setdefault(r["patient_uid"], (r["diagnosis"], r["avatar_region"]))
    W = {u: words(t) for u, (t, _) in case.items()}
    by_region = C.defaultdict(list)
    for u, (_, reg) in case.items(): by_region[reg].append(u)

    rarity, out = {}, []
    for u, (t, reg) in case.items():
        sims = [v for v in by_region[reg] if v != u and similar(W[u], W[v])]
        rarity[u] = "common" if len(sims) >= 5 else "medium" if sims else "rare"
        out.append({"patient_uid": u, "diagnosis": t, "region": reg, "n_similar_cases": len(sims), "rarity": rarity[u],
                    "example_similar": " | ".join(case[v][0] for v in sims[:3])})
    with open("case_rarity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("cases:", dict(C.Counter(rarity.values())))

    res = []
    for d in sorted({r["doctor"] for r in rows}):
        for g in ("common", "medium", "rare"):
            L = [[int(r[f"s{i}"] or 0) for i in (1, 2, 3)] for r in rows if r["doctor"] == d and rarity[r["patient_uid"]] == g]
            n = len(L); p = lambda k: round(100 * k / n, 1)
            res.append({"doctor": d, "rarity": g, "cases": n,
                        "exact_top1": p(sum(s[0] == 2 for s in L)), "exact_top3": p(sum(max(s) == 2 for s in L)),
                        "close_top1": p(sum(s[0] >= 1 for s in L)), "close_top3": p(sum(max(s) >= 1 for s in L))})
    with open("results_by_rarity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    print(f"{'doctor':14s} {'group':7s} {'cases':>5s}  exact top1/top3   close top1/top3")
    for r in res:
        print(f"{r['doctor']:14s} {r['rarity']:7s} {r['cases']:5d}  {r['exact_top1']:5.1f} / {r['exact_top3']:5.1f}    "
              f"{r['close_top1']:5.1f} / {r['close_top3']:5.1f}")

if __name__ == "__main__":
    main()
