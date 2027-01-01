"""
LLM failure analysis: an LLM reviewer reads each WRONG doctor answer and labels WHY it failed.

For every (doctor, case) whose first diagnosis is not exact (judge median < 2), the reviewer sees:
  the true diagnosis, the true injured spot, the patient conversation (incl. the 3D click reading),
  and the doctor's reasoning + top-3 + location
and answers with fixed labels:
  ERROR_TYPE   : WRONG_REGION / WRONG_INJURY_TYPE / WRONG_STRUCTURE / NEAR_MISS
  RARITY       : COMMON / UNCOMMON / RARE   (how often this injury is seen in sports medicine)
  flags (YES/NO): PATIENT_INFO_MISSING, LOCATION_ERROR, EVIDENCE_PROBLEM, REASONING_PROBLEM, NEEDS_IMAGING
  MAIN_CAUSE   : the ONE flag (or RARE_KNOWLEDGE) that best explains the failure

    python failure_llm.py --model llama3.3-70b --per_doctor 3 --show          # print 3 prompts, no model loaded
    python failure_llm.py --model llama3.3-70b --per_doctor 200               # 200 wrong answers per doctor (1,000)
    python failure_llm.py --model llama3.3-70b --all --shard 0 --nshards 2    # every wrong answer, split over GPUs
    python failure_llm.py --summary                                           # tables for the paper (no GPU)
Input  : failure_input.csv   (one row per wrong answer: true diagnosis + spot, conversation, doctor's reasoning,
                               3 diagnoses, location, judges' scores). Uses step1_3d_llm.py only to load the model.
Output : failure_llm_<model>[_part<k>].csv
Tables : python failure_llm.py --summary      -> prints the tables and saves failure_llm_tables.csv
"""
import argparse, csv, glob, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step1_3d_llm as S

# ─── EDIT THIS PATH FOR YOUR SERVER ──────────────────────────────────
FOLDER = "."
INPUT  = FOLDER + "/failure_input.csv"   # every wrong answer + everything the reviewer needs to see
# ─────────────────────────────────────────────────────────────────────
DOCTORS = ["llama3.1-8b", "medgemma-4b", "qwen3-8b", "medgemma-27b", "qwen3.8-27b"]
FLAGS = ["PATIENT_INFO_MISSING", "LOCATION_ERROR", "EVIDENCE_PROBLEM", "REASONING_PROBLEM", "NEEDS_IMAGING"]
CAUSES = FLAGS + ["RARE_KNOWLEDGE"]

PROMPT = """You are a senior sports-medicine physician reviewing why an AI doctor got a diagnosis WRONG.
The AI doctor only had the patient conversation below (no physical exam, no X-ray, no MRI).

TRUE DIAGNOSIS (from the published case report): {true}
TRUE INJURED SPOT: {spot}, {side} side

PATIENT CONVERSATION (what the AI doctor saw):
{dialogue}

AI DOCTOR'S ANSWER
REASONING: {reasoning}
DIAGNOSIS 1: {dx1}
DIAGNOSIS 2: {dx2}
DIAGNOSIS 3: {dx3}
LOCATION: {location}

Answer every item below. Use ONLY the labels given. Base your answers on the conversation, not on what a real
exam would show.

1. ERROR_TYPE - compare DIAGNOSIS 1 with the true diagnosis:
   WRONG_REGION      = a different body region (e.g. true knee, said hip)
   WRONG_INJURY_TYPE = right region, different kind of injury (e.g. ligament tear vs. meniscus tear, fracture vs. sprain)
   WRONG_STRUCTURE   = right region and kind of injury, different structure (e.g. ACL tear vs. PCL tear)
   NEAR_MISS         = almost the same injury (a broader or slightly different name for it)

2. RARITY - how often a sports-medicine clinic sees the TRUE diagnosis:
   COMMON = seen every week (e.g. ankle sprain, ACL tear); UNCOMMON = a few times a year; RARE = most doctors never see it

3. Flags - answer YES or NO for each:
   PATIENT_INFO_MISSING = facts needed to reach the true diagnosis are NOT in the conversation
                          (the patient did not know, said "not sure", or was never asked)
   LOCATION_ERROR       = the 3D click reading OR the doctor's LOCATION is a different body part or side than the true spot
   EVIDENCE_PROBLEM     = the doctor ignored, misread or invented patient facts
   REASONING_PROBLEM    = the facts in the conversation point to the true diagnosis (or away from DIAGNOSIS 1),
                          but the doctor's reasoning still chose DIAGNOSIS 1 or did not explain why it beats the others
   NEEDS_IMAGING        = from symptoms alone the true diagnosis cannot be told apart from DIAGNOSIS 1;
                          an exam or imaging would be needed

4. MAIN_CAUSE - the ONE reason that best explains the failure:
   PATIENT_INFO_MISSING, LOCATION_ERROR, EVIDENCE_PROBLEM, REASONING_PROBLEM, NEEDS_IMAGING,
   or RARE_KNOWLEDGE (the true diagnosis is rare and the doctor did not consider it although the facts allowed it)

Answer in exactly this format, one item per line:
ERROR_TYPE: <label>
RARITY: <label>
PATIENT_INFO_MISSING: <YES/NO>
LOCATION_ERROR: <YES/NO>
EVIDENCE_PROBLEM: <YES/NO>
REASONING_PROBLEM: <YES/NO>
NEEDS_IMAGING: <YES/NO>
MAIN_CAUSE: <label>
WHY: <one sentence>"""

LABELS = {"ERROR_TYPE": ["WRONG_REGION", "WRONG_INJURY_TYPE", "WRONG_STRUCTURE", "NEAR_MISS"],
          "RARITY": ["COMMON", "UNCOMMON", "RARE"], "MAIN_CAUSE": CAUSES, **{f: ["YES", "NO"] for f in FLAGS}}

def pick(text, name):
    """value of 'NAME: value' -> one of the allowed labels ('' if missing)."""
    m = re.findall(rf"{name}\s*[:\-]\s*\**\s*([A-Z_ ]+)", S.final_part(text).upper())
    if not m: return ""
    v = m[-1].strip().replace(" ", "_")
    return next((l for l in LABELS[name] if v.startswith(l)), "")

# ── tables for the paper (python failure_llm.py --summary) ──
def summary(files):
    csv.field_size_limit(10**9)
    rows = {}
    for p in files:
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r["ok"] == "True": rows[r["key"]] = r
    rows = list(rows.values()); out = []
    print(f"{len(rows)} reviewed wrong answers\n")

    groups = DOCTORS + ["ALL"]
    for title, col, vals in [("1. ERROR TYPE (% of wrong answers)", lambda r, v: r["ERROR_TYPE"] == v, LABELS["ERROR_TYPE"]),
                             ("2. MAIN CAUSE (% of wrong answers)", lambda r, v: r["MAIN_CAUSE"] == v, CAUSES),
                             ("3. FLAGS = YES (% of wrong answers; several per answer)", lambda r, v: r[v] == "YES", FLAGS)]:
        print(title); print(f"  {'doctor':14s} {'n':>5s} " + " ".join(f"{v[:17]:>18s}" for v in vals))
        for g in groups:
            L = rows if g == "ALL" else [r for r in rows if r["doctor"] == g]
            if not L: continue
            pct = {v: 100 * sum(col(r, v) for r in L) / len(L) for v in vals}
            print(f"  {g:14s} {len(L):5d} " + " ".join(f"{pct[v]:18.1f}" for v in vals))
            out.append({"table": title, "group": g, "n": len(L), **{v: round(pct[v], 1) for v in vals}})
        print()
    print("4. MAIN CAUSE by RARITY (% within each rarity level)")
    print(f"  {'rarity':14s} {'n':>5s} " + " ".join(f"{v[:17]:>18s}" for v in CAUSES))
    for g in ["COMMON", "UNCOMMON", "RARE"]:
        L = [r for r in rows if r["RARITY"] == g]
        if not L: continue
        pct = {v: 100 * sum(r["MAIN_CAUSE"] == v for r in L) / len(L) for v in CAUSES}
        print(f"  {g:14s} {len(L):5d} " + " ".join(f"{pct[v]:18.1f}" for v in CAUSES))
        out.append({"table": "4. MAIN CAUSE by RARITY", "group": g, "n": len(L), **{v: round(pct[v], 1) for v in CAUSES}})
    print("\n5. CHECK: LLM says REASONING_PROBLEM vs. judges' COHERENCE score")
    for c in ("0", "1", "2"):
        L = [r for r in rows if r["coherence"] == c]
        if L: print(f"  coherence {c}: n={len(L):5d}  REASONING_PROBLEM=YES {100*sum(r['REASONING_PROBLEM']=='YES' for r in L)/len(L):5.1f}%")
    with open(f"{FOLDER}/failure_llm_tables.csv", "w", newline="", encoding="utf-8") as f:
        keys = sorted({k for o in out for k in o}, key=lambda k: (k not in ("table", "group", "n"), k))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out)
    print("\nsaved failure_llm_tables.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.3-70b", help="a model that is NOT one of the doctors")
    ap.add_argument("--per_doctor", type=int, default=200, help="random wrong answers per doctor (ignored with --all)")
    ap.add_argument("--all", action="store_true", help="every wrong answer (about 8,000)")
    ap.add_argument("--show", action="store_true", help="only print the prompts, do not load a model")
    ap.add_argument("--summary", action="store_true", help="only make the tables from the finished review files")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    csv.field_size_limit(10**9)
    if a.summary: return summary(sorted(glob.glob(f"{FOLDER}/failure_llm_{a.model}*.csv")))
    wrong = list(csv.DictReader(open(INPUT, encoding="utf-8")))          # already only the wrong answers
    rng = random.Random(2026); items = []
    for d in DOCTORS:
        w = sorted([r for r in wrong if r["doctor"] == d], key=lambda r: r["patient_uid"])
        items += w if a.all else rng.sample(w, min(a.per_doctor, len(w)))
    base = f"{FOLDER}/failure_llm_{a.model}.csv"
    path = base if a.nshards == 1 else base.replace(".csv", f"_part{a.shard}.csv")
    done = set()
    for p in glob.glob(base.replace(".csv", "*.csv")):
        done |= {r["key"] for r in csv.DictReader(open(p, encoding="utf-8")) if r["ok"] == "True"}
    items = [r for i, r in enumerate(items) if i % a.nshards == a.shard and f"{r['doctor']} ||| {r['patient_uid']}" not in done]
    print(f"{len(items)} wrong answers to review with {a.model} -> {path}", flush=True)

    def prompt(r):
        return PROMPT.format(true=r["true_diagnosis"], spot=r["true_spot"], side=r["true_side"], dialogue=r["conversation"],
                             reasoning=r["reasoning"], dx1=r["dx1"], dx2=r["dx2"], dx3=r["dx3"], location=r["location"])
    if a.show:
        for r in items[:3]: print(prompt(r), "\n" + "=" * 100)
        return
    fields = ["key", "doctor", "patient_uid", "true", "dx1", "judge_s1", "coherence", "evidence", "loc_score"] + \
             list(LABELS) + ["why", "ok", "model", "response"]
    new = not os.path.exists(path); S.load(a.model)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new: w.writeheader()
        for i, r in enumerate(items, 1):
            out = S.generate(a.model, prompt(r))
            lab = {k: pick(out, k) for k in LABELS}
            why = (re.findall(r"WHY\s*:\s*(.+)", S.final_part(out)) or [""])[-1].strip()
            w.writerow({"key": f"{r['doctor']} ||| {r['patient_uid']}", "doctor": r["doctor"], "patient_uid": r["patient_uid"],
                        "true": r["true_diagnosis"], "dx1": r["dx1"], "judge_s1": r["judge_s1"], "coherence": r["coherence"],
                        "evidence": r["evidence"], "loc_score": r["loc_score"], **lab, "why": why,
                        "ok": all(lab.values()), "model": a.model, "response": out})
            f.flush()
            if i <= 5 or i % 20 == 0:
                print(f"[{i}/{len(items)}] {r['doctor']} {r['patient_uid']} | {lab['ERROR_TYPE']} | {lab['MAIN_CAUSE']}", flush=True)
    S.unload()

if __name__ == "__main__":
    main()
