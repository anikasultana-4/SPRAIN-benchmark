"""
Step 1d-a: make the SCL dialogue for every case ONCE (the patient side does not depend on the doctor model).

For each case in cases_final_2k.csv:
  1. opening message: the patient AI (Gemma 4) writes the first message from its fact sheet, in the same style as the
     100-case benchmark (age, sport, what happened, symptoms; the body part only as "my leg / arm / back..."),
  2. the CLICK turn, filled in automatically by the system (not written by the patient):
       Doctor: "Please click on the 3D body model where it hurts."
       [system] the click's raw 3D data (bone, hit point, normal, ...) and the automatic 3D reading (vote3raw)
  3. the fixed SCL questions (15 intake questions + the movement questions for the READ body part, pain 0-10),
     each answered by the patient AI from the fact sheet only (rule v2: "I don't remember" when the sheet is silent).
Same prompts and rules as chat_benchmark.py (SCL).

    python make_dialogues_2k.py --limit 5                 # quick test
    python make_dialogues_2k.py                           # all (resumes)
    python make_dialogues_2k.py --shard 0 --nshards 3     # split over 3 GPUs: run shards 0,1,2 in 3 terminals
Output: dialogues_2k.jsonl  (or dialogues_2k_part<k>.jsonl per shard; merge with --merge)
"""
import argparse, csv, glob, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat_benchmark import (LM, PATIENT_PROMPT, UNKNOWN_NEW, WHERE_VAGUE, CHECKLIST,
                            motion_questions, final_part, leak_words)

# ─── EDIT THESE PATHS FOR YOUR SERVER ────────────────────────────────
CASES_CSV = "cases_final_2k.csv"
FACTS_CSV = "patient_facts_2k.csv"
OUT       = "dialogues_2k_v2.jsonl"   # v1 (exact body words, few pain numbers) = dialogues_2k.jsonl
# ─────────────────────────────────────────────────────────────────────
VAGUE = {"knee": "leg", "foot": "foot", "thigh": "leg", "calf": "leg", "upper arm": "arm",
         "lower arm": "arm", "hand": "hand", "back": "back", "neck": "neck", "head": "head"}
# v2 fix 1+2: the patient never names the exact body part (the 3D click gives the location). Any of these words in
# the opening or an answer -> one retry with a reminder, then the word is replaced by the vague word.
EXACT = (r"knee ?caps?|knees?|patella|ankles?|shoulders?|shoulder blades?|collar ?bones?|elbows?|wrists?|hips?|heels?|"
         r"fingers?|thumbs?|toes?|shins?|calf|calves|thighs?|groin|buttocks?|bottom|achilles|tendons?|ligaments?|"
         r"hamstrings?|quadriceps|quads?|forearms?|upper arm|lower leg|knuckles?|palms?|arch|instep|spine|"
         r"lower back|upper back|eyes?|eye ?brows?|jaw|cheek ?bones?|cheeks?|nose|chin|forehead|skull|temple|"
         r"pelvis|ribs?|chest|neck|back|foot|feet|hand|arm|leg")
def exact_words(text, vague):
    allowed = {"foot": {"foot", "feet"}, "hand": {"hand"}, "arm": {"arm"}, "leg": {"leg"}, "back": {"back"},
               "neck": {"neck"}, "head": {"head"}}.get(vague, set())
    found = {m.group(0).lower() for m in re.finditer(rf"\b({EXACT})\b", text, re.I)}
    # "back" as in "came back", "neck"/"arm"/"leg"/"hand"/"foot" of OTHER parts are fine; only words naming a
    # specific place other than the allowed vague word count
    generic = {"back", "neck", "foot", "feet", "hand", "arm", "leg"}
    return sorted(w for w in found if w not in allowed and w not in generic)
def make_vague(text, vague):
    return re.sub(rf"\b(?:{EXACT})\b", lambda m: m.group(0) if m.group(0).lower() in
                  {"back", "neck", "foot", "feet", "hand", "arm", "leg"} else vague, text, flags=re.I)

WHERE_STRICT = ("- Never name the exact body part (such as knee, ankle, shoulder, elbow, wrist, hip, heel, finger, toe, "
                "tendon). Call it only \"my {vague}\". If asked where it hurts, say it is the spot you clicked on the "
                "3D body model and describe only what you feel there.\n")
# v2 fix 3: pain numbers are ESTIMATED from the facts (case reports rarely give numbers)
ESTIMATE_RULE = ('- This question asks for a pain number from 0 to 10. Your facts may not give a number: estimate one '
                 'that fits what your facts say about your pain (how bad it is, which movements make it worse, what you '
                 'cannot do). First say yes or no, then the number. Say 0 only if your facts say it does not hurt.')
NUMBER_KINDS = {"pain_severity", "motion"}

OPENING_PROMPT = """You are a patient writing your FIRST message to an online sports doctor.
Your facts:
{facts}

Write the message in the first person, in plain everyday words, 3 to 7 sentences:
- start with your age, sex and sport, e.g. "I'm a 24-year-old man and I play football."
- then how and when it started, and the main things you feel or cannot do.
- refer to the injured body part ONLY as "my {vague}" - NEVER name the exact place (no words like knee, ankle,
  shoulder, elbow, wrist, hip, heel, finger, thumb, toe, shin, thigh, tendon, ligament, bone names).
- never name a disease or diagnosis, and never mention scans, X-rays or test results.
- end with: "What could this be?"
Write only the message."""

CLICK_Q = "Please click on the 3D body model on the spot where it hurts."
CLICK_SYSTEM = "[3D click recorded] Automatic reading of the clicked spot: {bp}, {side} side."

def merge():
    out = {}
    for p in sorted(glob.glob(OUT.replace(".jsonl", "_part*.jsonl"))) + ([OUT] if os.path.exists(OUT) else []):
        for line in open(p, encoding="utf-8"):
            d = json.loads(line); out[d["patient_uid"]] = d
    with open(OUT, "w", encoding="utf-8") as f:
        for d in out.values(): f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"merged {len(out)} dialogues -> {OUT}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="gemma4-31b"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge: return merge()
    csv.field_size_limit(10**9)
    out_path = OUT if a.nshards == 1 else OUT.replace(".jsonl", f"_part{a.shard}.jsonl")
    cases = list(csv.DictReader(open(CASES_CSV, encoding="utf-8")))
    facts = {r["patient_uid"]: r["facts"] for r in csv.DictReader(open(FACTS_CSV, encoding="utf-8"))}
    cases = [c for i, c in enumerate(cases) if i % a.nshards == a.shard and c["patient_uid"] in facts]
    done = set()
    for p in glob.glob(OUT.replace(".jsonl", "*.jsonl")):
        done |= {json.loads(l)["patient_uid"] for l in open(p, encoding="utf-8")}
    todo = [c for c in cases if c["patient_uid"] not in done]
    if a.limit: todo = todo[: a.limit]
    print(f"shard {a.shard}/{a.nshards}: {len(todo)} dialogues to make ({len(done)} already done)")
    if not todo: return
    lm = LM(a.patient, 0)
    with open(out_path, "a", encoding="utf-8") as f:
        for i, c in enumerate(todo, 1):
            t0 = time.time(); uid = c["patient_uid"]; fs = facts[uid]
            vague = VAGUE.get(c["avatar_region"], "body"); fixes = 0
            op = OPENING_PROMPT.format(facts=fs, vague=vague)
            opening = final_part(lm.chat([{"role": "user", "content": op}], 300)).strip().strip('"')
            if exact_words(opening, vague):          # retry once with a reminder, then replace the words
                bad = ", ".join(exact_words(opening, vague))
                opening = final_part(lm.chat([{"role": "user", "content": op + f"\n\nIMPORTANT: do not use the words: {bad}. "
                                               f"Say only \"my {vague}\"."}], 300)).strip().strip('"')
                if exact_words(opening, vague): opening = make_vague(opening, vague); fixes += 1
            bp, sd = c["location_body_part"].strip(), c["location_side"].strip()
            # the click turn: data come from the system (Unreal click + 3D reader), the patient only clicks
            click = {"kind": "click", "doctor": CLICK_Q, "patient": "(clicks on the 3D body model)",
                     "system": CLICK_SYSTEM.format(bp=bp.rstrip("."), side=sd.rstrip(".").lower()) if bp else
                               "[3D click recorded] The spot could not be read automatically.",
                     "click_3d": {k: c[k] for k in ("point_file", "bone", "hit_point", "hit_normal", "bone_pos",
                                                    "actor_fwd", "actor_right")},
                     "reading_body_part": bp, "reading_side": sd}
            msg = opening
            history = f"Patient: {msg}\nDoctor: {CLICK_Q}\nPatient: (clicks on the 3D body model)"
            turns, leaks = [click], set(leak_words(opening, c["diagnosis"]))
            for kind, q in CHECKLIST + motion_questions(bp):
                rule = ESTIMATE_RULE if kind in NUMBER_KINDS else UNKNOWN_NEW
                pp = PATIENT_PROMPT.format(facts=fs, unknown_rule=rule, where_rule=WHERE_STRICT.format(vague=vague),
                                           history=history, question=q)
                ans = re.split(r"\bDoctor:", final_part(lm.chat([{"role": "user", "content": pp}])))[0].strip()
                if exact_words(ans, vague):
                    bad = ", ".join(exact_words(ans, vague))
                    ans = re.split(r"\bDoctor:", final_part(lm.chat([{"role": "user", "content": pp.replace(
                        "\nPatient:", f"\n(Do not use the words: {bad}. Say only \"my {vague}\".)\nPatient:")}])))[0].strip()
                    if exact_words(ans, vague): ans = make_vague(ans, vague); fixes += 1
                history += f"\nDoctor: {q}\nPatient: {ans}"
                turns.append({"kind": kind, "doctor": q, "patient": ans})
                leaks.update(leak_words(ans, c["diagnosis"]))
            f.write(json.dumps({"patient_uid": uid, "diagnosis": c["diagnosis"], "avatar_region": c["avatar_region"],
                                "spot_name": c["spot_name"], "click_side": c["click_side"], "location_text": c["location_text"],
                                "opening_message": opening, "message": msg, "turns": turns, "patient_model": a.patient,
                                "version": "v2", "word_fixes": fixes,
                                "leak_words": sorted(leaks), "seconds": round(time.time() - t0, 1)}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {uid} | {c['diagnosis'][:40]} | {len(turns) - 1} Q | {time.time() - t0:.0f}s"
                  + (f" | leak: {','.join(sorted(leaks))}" if leaks else ""), flush=True)

if __name__ == "__main__":
    main()
