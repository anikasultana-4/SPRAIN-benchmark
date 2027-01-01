"""
Merge the doctors' answers with the three judges' scores (median of 3) and build the failure-analysis input.

Inputs (all in the working folder):
    cases_final_2k.csv, dialogues_2k_v2.jsonl
    diagnoses_2k_<doctor>.csv                      (main run, with the 3D click)
    judge_pairs_<judge>[_part<k>].csv              (diagnosis correctness, 0/1/2)
    judge_reason_<judge>[_part<k>].csv             (blind reasoning scores: evidence / coherence / location)
Outputs:
    scored_all.csv      one row per (doctor, case): s1-s3 = median judge score of diagnoses 1-3,
                        evidence / coherence / loc_score = median reasoning scores (+ each judge's score)
    failure_input.csv   one row per answer whose first diagnosis is given but not exact (median s1 < 2),
                        with the conversation and the doctor's reasoning, for failure_llm.py

    python make_scored_all.py
"""
import csv, glob, json, re
import pandas as pd

csv.field_size_limit(10**9)
DOCTORS = ["llama3.1-8b", "medgemma-4b", "qwen3-8b", "medgemma-27b", "qwen3.8-27b"]
JUDGES = {"phi4-14b": "phi", "mistral-24b": "mis", "llama3.3-70b": "lla"}
REASON = {"evidence": "evidence", "coherence": "coherence", "location": "loc_score"}


def load(prefix, judge, cols):
    files = sorted(glob.glob(f"{prefix}_{judge}.csv") + glob.glob(f"{prefix}_{judge}_part*.csv"))
    d = pd.concat([pd.read_csv(f, usecols=cols) for f in files], ignore_index=True)
    return d[d.score_ok == True].drop_duplicates("key", keep="last").set_index("key")


def median(values):
    v = sorted(x for x in values if pd.notna(x))
    return v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2 if v else None


pairs = {j: load("judge_pairs", j, ["key", "score", "score_ok"])["score"].to_dict() for j in JUDGES}
reason = {j: load("judge_reason", j, ["key", "evidence", "coherence", "location", "score_ok"]) for j in JUDGES}

rows = []
for doc in DOCTORS:
    files = sorted(glob.glob(f"diagnoses_2k_{doc}.csv") + glob.glob(f"diagnoses_2k_{doc}_part*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d.sort_values("ok").drop_duplicates("patient_uid", keep="last")          # keep a finished answer if any
    for _, r in d.iterrows():
        out = {k: r[k] for k in ["doctor", "patient_uid", "diagnosis", "avatar_region", "ok", "location"]}
        for i in (1, 2, 3):
            p = r[f"dx{i}"]
            key = f"{r.diagnosis} ||| {p}"
            m = median([pairs[j].get(key) for j in JUDGES]) if isinstance(p, str) and p.strip() else None
            out[f"dx{i}"], out[f"s{i}"] = p, int(m) if m is not None else 0
        key = f"{doc} ||| {r.patient_uid}"
        for col, name in REASON.items():
            per = {JUDGES[j]: (reason[j].at[key, col] if key in reason[j].index else None) for j in JUDGES}
            m = median(per.values())
            out[name] = m
            for short, v in per.items():
                out[f"{name}_{short}"] = v
        out["response"] = r.response
        rows.append(out)

S = pd.DataFrame(rows)
cols = ["doctor", "patient_uid", "diagnosis", "avatar_region", "ok", "location", "dx1", "s1", "dx2", "s2", "dx3", "s3"]
for name in REASON.values():
    cols += [name] + [f"{name}_{s}" for s in ("phi", "mis", "lla")]
S[cols].to_csv("scored_all.csv", index=False)
print("scored_all.csv:", len(S), "rows")

# ---- failure-analysis input: every answer whose first diagnosis is not exact --------------------------
cases = pd.read_csv("cases_final_2k.csv").drop_duplicates("patient_uid").set_index("patient_uid")
conv = {}
for line in open("dialogues_2k_v2.jsonl", encoding="utf-8"):
    g = json.loads(line)
    t = [f"Patient: {g['opening_message']}"]
    for turn in g["turns"]:
        t.append(f"Doctor: {turn['doctor']}")
        t.append(f"Patient: {turn['patient']}" + (f" {turn['system']}" if turn.get("system") else ""))
    conv[g["patient_uid"]] = "\n".join(t)


def reasoning(resp):
    """text of the LAST 'REASONING:' block (thinking models may write several drafts before the answer)"""
    resp = str(resp).split("</think>")[-1]                       # drop a thinking model's hidden reasoning
    m = re.findall(r"REASONING:\s*(.*?)(?=\n\s*DIAGNOSIS 1:|$)", resp, re.S | re.I)
    return m[-1].strip() if m else ""


F = S[(S.s1 < 2) & S.dx1.fillna("").astype(str).str.strip().ne("")].copy()   # answers with a first diagnosis
F["true_diagnosis"] = F.diagnosis
F["true_spot"] = F.patient_uid.map(cases["spot_name"])
F["true_side"] = F.patient_uid.map(cases["click_side"])
F["conversation"] = F.patient_uid.map(conv)
F["reasoning"] = F.response.map(reasoning)
F["judge_s1"] = F.s1
F[["doctor", "patient_uid", "true_diagnosis", "true_spot", "true_side", "conversation", "reasoning",
   "dx1", "dx2", "dx3", "location", "judge_s1", "evidence", "coherence", "loc_score"]].to_csv("failure_input.csv", index=False)
print("failure_input.csv:", len(F), "wrong answers")
