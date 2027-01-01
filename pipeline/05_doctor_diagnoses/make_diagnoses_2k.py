"""
Step 1d-b: every doctor model reads the SAME finished dialogue (dialogues_2k.jsonl) and gives its top-3 diagnoses.
Doctor prompt = CHECKLIST_DOCTOR from chat_benchmark.py (the SCL doctor prompt), unchanged.
What the doctor reads: the patient's first message, then the intake: the 3D click turn (automatic reading of the
clicked spot) and the 15 fixed questions + movement questions with the patient's answers. Never the diagnosis.

    python make_diagnoses_2k.py --doctors medgemma-4b qwen3-8b --limit 5     # quick test
    python make_diagnoses_2k.py --doctors medgemma-4b qwen3-8b medgemma-27b qwen3.8-27b gpt-oss-120b
    python make_diagnoses_2k.py --doctors qwen3.8-27b --shard 0 --nshards 4   # one slow doctor split over 4 GPUs
    (one model at a time is loaded; already answered (doctor, case) pairs are skipped -> safe to restart)
    python make_diagnoses_2k.py --doctors qwen3-8b --variant no3d           # 3D ablation: same cases, no click
    python make_diagnoses_2k.py --doctors qwen3-8b --variant full_hint      # 3D + one guidance sentence
    python make_diagnoses_2k.py --doctors qwen3-8b --variant message        # baseline: first message only
Output: diagnoses_2k_<doctor>.csv  (ablation: diagnoses_2k_<doctor>@no3d.csv, doctor column "<doctor>@no3d"), one file per doctor  (doctor, patient_uid, true diagnosis, DIAGNOSIS 1-3, full response, ok = finished answer)
"""
import argparse, csv, glob, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step1_3d_llm as S                                   # model loading over several GPUs (device_map auto)
from chat_benchmark import CHECKLIST_DOCTOR, finished

# ─── EDIT THESE PATHS FOR YOUR SERVER ────────────────────────────────
DIALOGUES = "dialogues_2k_v2.jsonl"
OUT_CSV   = "diagnoses_2k_{doctor}.csv"   # one file per doctor -> doctors can run in parallel
# ─────────────────────────────────────────────────────────────────────

# ── 3D ablation (--variant) ──
#   full   : the normal pipeline (3D click + automatic reading)
#   no3d   : the click turn is removed and every "where I clicked ..." is replaced by "in that area";
#            everything else (patient answers, questions) stays identical
#   oracle : the click turn gives the TRUE injured spot as text (best case: a perfect location)
#   full_hint : full pipeline + one guidance sentence after the 3D reading (surface pain spot vs. deeper structure)
#   message   : baseline - only the patient's first message (no intake questions, no 3D click)
CLICK = re.compile(r"\b(right |just )?(here )?(in |at |on )?(the |that )?(exact |same )?((spot|place|area|point) )?"
                   r"(that |where |which )?I(\'ve| have)? (just )?clicked( on| at)?( it)?( on| in)?( the)?( 3D)?( body)?( model)?"
                   r"( on the (3D )?(body )?model)?", re.I)
def no_click(t):
    t = CLICK.sub("in that area", t)
    t = re.sub(r"\(?\s*(as )?(shown|marked|indicated) on the (3D )?(body )?model\)?", "", t, flags=re.I)
    t = re.sub(r"(on|in) the (3D )?(body )?model", "", t, flags=re.I)
    return re.sub(r"  +", " ", t)

HINT = (" Note: this is the spot where the patient feels the pain on the body surface; the injured structure may lie "
        "deeper (for example inside the joint), so use the history and mechanism to decide which structure is injured.")

def doctor_prompt(d, variant="full"):
    if variant == "message":                 # baseline: first message only
        p = CHECKLIST_DOCTOR.format(message=d["message"], qa="", extra="")
        p = p.replace("A patient sent a message and then answered a fixed set of intake questions.", "A patient sent a message.")
        return p.replace("\nIntake questions and answers:\n", "\n")
    qa = []
    for t in d["turns"]:
        if t["kind"] == "click":
            if variant == "no3d": continue
            system = t["system"] if variant == "full" else t["system"] + HINT if variant == "full_hint" else \
                f"[3D click recorded] Location of the injured spot: {d['spot_name']}, {d['click_side']} side."
            qa.append(f"Q: {t['doctor']}\nA: {t['patient']} {system}")
        else:
            qa.append(f"Q: {t['doctor']}\nA: {no_click(t['patient']) if variant == 'no3d' else t['patient']}")
    msg = no_click(d["message"]) if variant == "no3d" else d["message"]
    return CHECKLIST_DOCTOR.format(message=msg, qa="\n".join(qa), extra="")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doctors", nargs="+", required=True, choices=list(S.MODELS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--variant", choices=["full", "no3d", "oracle", "full_hint", "message"], default="full", help="3D ablation (see above)")
    ap.add_argument("--uids", default="", help="optional text file with one patient_uid per line (run only these cases)")
    a = ap.parse_args()
    csv.field_size_limit(10**9)
    dlg = [json.loads(l) for l in open(DIALOGUES, encoding="utf-8")]
    if a.uids:
        keep = {l.strip() for l in open(a.uids) if l.strip()}; dlg = [d for d in dlg if d["patient_uid"] in keep]
    if a.limit: dlg = dlg[: a.limit]
    fields = ["doctor", "patient_uid", "diagnosis", "avatar_region", "dx1", "dx2", "dx3", "location", "ok", "seconds", "response"]
    for doc in a.doctors:
        name = doc if a.variant == "full" else f"{doc}@{a.variant}"      # e.g. qwen3-8b@no3d (own file, own name)
        base = OUT_CSV.format(doctor=name)
        # several copies of one doctor can run on different GPUs (--shard k --nshards n): each writes its own part file
        path = base if a.nshards == 1 else base.replace(".csv", f"_part{a.shard}.csv")
        done = set()                     # cases with a finished answer (in ANY file of this doctor) are skipped
        for p in glob.glob(base.replace(".csv", "*.csv")):
            done |= {r["patient_uid"] for r in csv.DictReader(open(p, encoding="utf-8")) if r["ok"] == "True" and r["doctor"] == name}
        todo = [d for i, d in enumerate(dlg) if i % a.nshards == a.shard and d["patient_uid"] not in done]
        print(f"{name}: {len(todo)} cases to diagnose -> {path}", flush=True)
        if not todo: continue
        new = not os.path.exists(path)
        S.load(doc)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new: w.writeheader()
            for i, d in enumerate(todo, 1):
                t0 = time.time()
                resp = S.generate(doc, doctor_prompt(d, a.variant))
                ok = finished(doc, resp)
                g = (lambda k: S.field(resp, k)) if ok else (lambda k: "")
                w.writerow({"doctor": name, "patient_uid": d["patient_uid"], "diagnosis": d["diagnosis"],
                            "avatar_region": d["avatar_region"], "dx1": g("DIAGNOSIS 1"), "dx2": g("DIAGNOSIS 2"),
                            "dx3": g("DIAGNOSIS 3"), "location": g("LOCATION"), "ok": ok,
                            "seconds": round(time.time() - t0, 1), "response": resp})
                f.flush()
                print(f"[{doc} {i}/{len(todo)}] {d['patient_uid']} | true: {d['diagnosis'][:35]} | 1st: {g('DIAGNOSIS 1')[:35]}"
                      + ("" if ok else "  (UNFINISHED)"), flush=True)
        S.unload()

if __name__ == "__main__":
    main()
