"""
Judge the doctors' answers with 3 independent judge models (Mistral-24B, Phi-4, Llama-3.3-70B); final = median.

  --job pairs   DIAGNOSIS CORRECTNESS 0/1/2 for every unique (true diagnosis, predicted diagnosis) pair.
                Pairs that share no meaningful word (after expanding abbreviations like ACL) are 0 without a judge
                (same quick filter as all earlier scoring); every other pair goes to the judge. Each pair once.
  --job reason  REASONING QUALITY of every (doctor, case) answer, judged BLIND (the judge never sees the true
                diagnosis): EVIDENCE 0-2, COHERENCE 0-2, LOCATION 0-2.

    python judge_2k.py --job pairs  --judge phi4-14b --limit 20        # quick test
    python judge_2k.py --job pairs  --judge mistral-24b                 # all (resumes)
    python judge_2k.py --job reason --judge phi4-14b --shard 0 --nshards 2   # split over GPUs
    python judge_2k.py --job pairs --judge phi4-14b --pairs_file v2_pairs_to_judge.csv   # corrector v2 suggestions
Inputs : dialogues_2k_v2.jsonl and every diagnoses_2k_<doctor>*.csv in the folder (finished doctors)
Outputs: judge_pairs_<judge>[_part<k>].csv , judge_reason_<judge>[_part<k>].csv
"""
import argparse, csv, glob, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step1_3d_llm as S

# ─── EDIT THESE PATHS FOR YOUR SERVER ────────────────────────────────
FOLDER    = "."
DIALOGUES = FOLDER + "/dialogues_2k_v2.jsonl"
# ─────────────────────────────────────────────────────────────────────
JUDGES = ["mistral-24b", "phi4-14b", "llama3.3-70b"]
DOCTORS = {"medgemma-4b", "qwen3-8b", "llama3.1-8b", "medgemma-27b", "qwen3.8-27b"}   # gpt-oss-120b was dropped

PAIR_PROMPT = """You are grading a sports-medicine diagnosis against the true diagnosis.

True diagnosis: {true}
Predicted diagnosis: {pred}

Score:
2 = the SAME injury in the SAME structure (wording may differ; e.g. "ACL tear" = "anterior cruciate ligament rupture").
    Extra detail in one of them is fine if the core injury and structure are the same.
1 = CLOSE but not the same: the right structure with a different injury type, or the same injury type in a
    neighbouring structure of the same joint (e.g. "PCL tear" for "ACL tear", "ankle sprain" for "ATFL tear").
0 = a different injury or a different structure.
If the true diagnosis names several injuries (e.g. "ACL rupture with medial meniscus tear"), a prediction that names
the MAIN (first-named) injury correctly scores 2; one that names only a secondary injury scores at most 1.

Answer in exactly this format:
REASON: <one sentence>
SCORE: <0, 1 or 2>"""

REASON_PROMPT = """You are reviewing a doctor's reasoning. You do NOT know the correct diagnosis; judge only the reasoning.

What the patient said (first message, the 3D click reading, and the intake answers):
{dialogue}

The doctor's answer:
REASONING: {reasoning}
DIAGNOSIS 1: {dx1}
DIAGNOSIS 2: {dx2}
DIAGNOSIS 3: {dx3}
LOCATION: {location}

Score each. Be strict: give 2 only when the condition is clearly met.
EVIDENCE (0-2): 2 = cites at least THREE specific facts the patient gave, including at least one answer from the
   intake questions (a pain number, a movement answer, or a yes/no symptom), not only the first message;
   1 = one or two specific facts, or only facts from the first message; 0 = no patient facts, or facts the patient never gave.
COHERENCE (0-2): 2 = the cited facts point to DIAGNOSIS 1 MORE than to DIAGNOSIS 2 and 3, and the reasoning says why
   it prefers DIAGNOSIS 1; 1 = the facts fit DIAGNOSIS 1 but do not separate it from the alternatives;
   0 = the facts do not lead to DIAGNOSIS 1 or contradict it.
LOCATION (0-2): 2 = LOCATION names the SAME body part AND the SAME side as the 3D click reading;
   1 = the same body region but a different part, or the side is missing; 0 = a different region or side, or no location.

Answer in exactly this format:
REASON: <one or two sentences>
EVIDENCE: <0-2>
COHERENCE: <0-2>
LOCATION: <0-2>"""

# ── quick filter: pairs with no shared meaningful word are 0 without a judge ──
ABBR = {"acl": "anterior cruciate ligament", "pcl": "posterior cruciate ligament", "mcl": "medial collateral ligament",
 "lcl": "lateral collateral ligament", "ucl": "ulnar collateral ligament", "tfcc": "triangular fibrocartilage complex",
 "ocd": "osteochondritis dissecans", "ac": "acromioclavicular", "sc": "sternoclavicular", "fai": "femoroacetabular impingement",
 "itb": "iliotibial band", "pvns": "pigmented villonodular synovitis", "mtss": "medial tibial stress syndrome",
 "slap": "superior labrum anterior posterior", "atfl": "anterior talofibular ligament", "cfl": "calcaneofibular ligament",
 "ecu": "extensor carpi ulnaris", "fhl": "flexor hallucis longus", "pfps": "patellofemoral pain syndrome",
 "mtp": "metatarsophalangeal", "pip": "proximal interphalangeal", "dip": "distal interphalangeal", "cmc": "carpometacarpal",
 "oa": "osteoarthritis", "dvt": "deep vein thrombosis", "tos": "thoracic outlet syndrome", "si": "sacroiliac",
 "mpfl": "medial patellofemoral ligament", "avn": "avascular necrosis", "oclt": "osteochondral lesion talus"}
STOP = set("""the a an of and or with without in on at to from by for after during due left right bilateral acute chronic
partial complete isolated traumatic recurrent possible likely less more probable suspected grade type minor major mild severe
injury injuries lesion syndrome pain disorder condition related secondary associated case cases athlete player patient young
old tear tears torn rupture ruptures ruptured fracture fractures strain sprain sprained strains sprains damage dysfunction
problem issue muscle tendon ligament bone joint area side versus vs etc including such as e g i other something either both
not but given""".split())
def _words(s):
    s = s.lower(); t = re.sub(r"\([^)]*\)", " ", s); s = t if len(t.strip()) > 3 else s
    out = []
    for w in re.findall(r"[a-z]+", s): out += ABBR[w].split() if w in ABBR else [w]
    return [w for w in out if w not in STOP and len(w) > 2]
def _stem(w):
    for suf in ("itis", "osis", "opathy", "ial", "al", "ar", "ic", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4: return w[: -len(suf)]
    return w
def share_word(a, b): return bool({_stem(x) for x in _words(a)} & {_stem(x) for x in _words(b)})

def doctor_rows():
    rows = {}
    for p in sorted(glob.glob(FOLDER + "/diagnoses_2k_*.csv")):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r["ok"] == "True" and r["doctor"] in DOCTORS: rows[(r["doctor"], r["patient_uid"])] = r      # last finished answer wins
    return rows

def dialogue_text(d):
    lines = [f"Patient: {d['message']}"]
    for t in d["turns"]:
        lines.append(f"Doctor: {t['doctor']}")
        lines.append(f"Patient: {t['patient']}" + (f" {t['system']}" if t["kind"] == "click" else ""))
    return "\n".join(lines)

def num(text, name, hi):
    v = S.field(text, name); m = re.search(r"\d", v)
    return int(m.group(0)) if m and 0 <= int(m.group(0)) <= hi else ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=["pairs", "reason"], required=True)
    ap.add_argument("--judge", choices=JUDGES, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--pairs_file", default="", help="judge only the (true, pred) pairs in this csv (corrector v2)")
    a = ap.parse_args()
    csv.field_size_limit(10**9)
    base = f"{FOLDER}/judge_{a.job}{'_v2' if a.pairs_file else ''}_{a.judge}.csv"
    path = base if a.nshards == 1 else base.replace(".csv", f"_part{a.shard}.csv")
    done = set()
    for p in glob.glob(base.replace(".csv", "*.csv")):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r["score_ok"] == "True": done.add(r["key"])
    dr = {} if a.pairs_file else doctor_rows()
    if a.job == "pairs":
        if a.pairs_file:
            pairs = sorted({(r["true"], r["pred"]) for r in csv.DictReader(open(a.pairs_file, encoding="utf-8"))})
        else:
            pairs = sorted({(r["diagnosis"], r[k]) for r in dr.values() for k in ("dx1", "dx2", "dx3") if r[k]})
        items = [{"key": f"{t} ||| {p}", "true": t, "pred": p} for t, p in pairs]
        fields = ["key", "true", "pred", "filter", "score", "score_ok", "judge", "response"]
    else:
        dlg = {json.loads(l)["patient_uid"]: json.loads(l) for l in open(DIALOGUES, encoding="utf-8")}
        items = [{"key": f"{doc} ||| {uid}", "doctor": doc, "uid": uid, "row": r} for (doc, uid), r in sorted(dr.items()) if uid in dlg]
        fields = ["key", "doctor", "patient_uid", "evidence", "coherence", "location", "score_ok", "judge", "response"]
    items = [it for i, it in enumerate(items) if i % a.nshards == a.shard and it["key"] not in done]
    if a.limit: items = items[: a.limit]
    print(f"{a.job} / {a.judge}: {len(items)} to judge ({len(done)} done) -> {path}", flush=True)
    if not items: return
    new = not os.path.exists(path); loaded = False
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new: w.writeheader()
        for i, it in enumerate(items, 1):
            if a.job == "pairs":
                if not share_word(it["true"], it["pred"]):            # quick filter: 0 without a judge
                    w.writerow({"key": it["key"], "true": it["true"], "pred": it["pred"], "filter": "no shared word",
                                "score": 0, "score_ok": True, "judge": a.judge, "response": ""}); continue
                if not loaded: S.load(a.judge); loaded = True
                out = S.generate(a.judge, PAIR_PROMPT.format(true=it["true"], pred=it["pred"]))
                sc = num(out, "SCORE", 2)
                w.writerow({"key": it["key"], "true": it["true"], "pred": it["pred"], "filter": "judged", "score": sc,
                            "score_ok": sc != "", "judge": a.judge, "response": out})
                msg = f"{it['true'][:35]} | {it['pred'][:35]} -> {sc}"
            else:
                if not loaded: S.load(a.judge); loaded = True
                r = it["row"]; d = dlg[it["uid"]]
                reasoning = (re.findall(r"REASONING:\s*(.*?)\n\s*\**DIAGNOSIS 1", S.final_part(r["response"]), re.S | re.I) or [""])[-1].strip()
                out = S.generate(a.judge, REASON_PROMPT.format(dialogue=dialogue_text(d), reasoning=reasoning or "(none)",
                                 dx1=r["dx1"], dx2=r["dx2"], dx3=r["dx3"], location=r["location"]))
                e, c, l = num(out, "EVIDENCE", 2), num(out, "COHERENCE", 2), num(out, "LOCATION", 2)
                w.writerow({"key": it["key"], "doctor": it["doctor"], "patient_uid": it["uid"], "evidence": e,
                            "coherence": c, "location": l, "score_ok": "" not in (e, c, l), "judge": a.judge, "response": out})
                msg = f"{it['doctor']} {it['uid']} -> E{e} C{c} L{l}"
            f.flush()
            if i % 20 == 0 or i <= 5: print(f"[{a.judge} {i}/{len(items)}] {msg}", flush=True)
    if loaded: S.unload()

if __name__ == "__main__":
    main()
