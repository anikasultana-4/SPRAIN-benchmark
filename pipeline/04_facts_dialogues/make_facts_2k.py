"""
Step 1c: patient fact sheets for the final cases (cases_final_2k.csv), patient model Gemma 4 31B; same prompt as the 100-case benchmark
(chat_benchmark.py --make_facts), with one addition: the injured SIDE is given, so the sheet matches the click
(needed for the cases whose side was assigned at random).

    python make_facts_2k.py --limit 50        # first 50, then check them by hand
    python make_facts_2k.py                   # all (resumes: sheets already made are skipped)

Output: patient_facts_2k.csv
  facts       the fact sheet (what the patient knows; no diagnosis, no test results)
  leak_words  diagnosis words found in the sheet  -> should be empty; fix or drop rows that are not
  side_check  ok / WRONG SIDE (sheet names the other side) / no side named
"""
import argparse, csv, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat_benchmark import FACTS_PROMPT, LM, final_part, leak_words

# ─── EDIT THESE PATHS FOR YOUR SERVER ────────────────────────────────
CASES_CSV = "cases_final_2k.csv"
OUT_CSV   = "patient_facts_2k.csv"
# ─────────────────────────────────────────────────────────────────────
SIDE_NOTE = ("\n\nIMPORTANT: the injured side is the patient's {side}. Whenever the fact sheet says which side, "
             "it must say {side} (even if the case report says otherwise).")

def side_check(facts, side):
    if side not in ("left", "right"): return "middle"
    other = "right" if side == "left" else "left"
    t = re.sub(r"\b(left|right)[- ]handed|\bright away|all right", " ", facts.lower())
    has, bad = re.search(rf"\b{side}\b", t), re.search(rf"\b{other}\b", t)
    return "ok" if has and not bad else "WRONG SIDE" if bad else "no side named"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="gemma4-31b"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    csv.field_size_limit(10**9)
    rows = list(csv.DictReader(open(CASES_CSV, encoding="utf-8")))
    done = set()
    if os.path.exists(OUT_CSV):
        done = {r["patient_uid"] for r in csv.DictReader(open(OUT_CSV, encoding="utf-8"))}
    todo = [r for r in rows if r["patient_uid"] not in done]
    if a.limit: todo = todo[: max(0, a.limit - len(done))]
    print(f"{len(done)} fact sheets done, {len(todo)} to make with {a.patient}")
    if not todo: return
    lm = LM(a.patient, 0)
    new = not os.path.exists(OUT_CSV)
    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["patient_uid", "diagnosis", "click_side", "side_source", "spot_name",
                                          "facts", "leak_words", "side_check", "model"])
        if new: w.writeheader()
        for i, r in enumerate(todo, 1):
            side = r["click_side"]
            prompt = FACTS_PROMPT.format(case=r["patient"][:12000])
            if side in ("left", "right"):          # put the side note just before "PATIENT FACT SHEET:"
                prompt = prompt.replace("\n\nPATIENT FACT SHEET:", SIDE_NOTE.format(side=side.upper()) + "\n\nPATIENT FACT SHEET:")
            facts = final_part(lm.chat([{"role": "user", "content": prompt}], 700))
            lw = leak_words(facts, r["diagnosis"]); sc = side_check(facts, side)
            w.writerow({"patient_uid": r["patient_uid"], "diagnosis": r["diagnosis"], "click_side": side,
                        "side_source": r["side_source"], "spot_name": r["spot_name"], "facts": facts,
                        "leak_words": " ".join(lw), "side_check": sc, "model": a.patient})
            f.flush()
            flag = (" LEAK:" + ",".join(lw) if lw else "") + ("" if sc in ("ok", "middle") else f" [{sc}]")
            print(f"[{i}/{len(todo)}] {r['patient_uid']} | {r['diagnosis'][:45]}{flag}", flush=True)
    rows = list(csv.DictReader(open(OUT_CSV, encoding="utf-8")))
    from collections import Counter
    print(f"\nsheets {len(rows)} | with leak words {sum(bool(r['leak_words']) for r in rows)} | "
          f"side: {dict(Counter(r['side_check'] for r in rows))}")

if __name__ == "__main__":
    main()
