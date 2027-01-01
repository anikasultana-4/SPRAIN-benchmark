"""
Step 1d - filter the 10,049 candidates down to the sports-injury cases used for linking (cases_3k.csv).

REWRITTEN VERSION. The original script for this step is not in the package. This file applies the same filters
as the paper (Sec. 2.1), but the LLM labels will not be identical to the original run, so the count may
differ slightly from 2,698.

Inputs (outputs of the three collection scripts):
  pubmed_sports_candidates.csv   (pubmed_sports_cases.py)   7,490 rows
  pmc_sports.csv                 (PMC.py)                   2,110 rows
  open_patients_sports.csv       (Missed_Cases.py)            449 rows

Filters, in order:
  A. rules (no model)
     1. sport and injury event in the same sentence   (same regex as pubmed_sports_cases.py)
     2. not an exam-style vignette                     (USMLE-style question wording)
     3. case text of at least 600 characters
  B. LLM labels (Gemma-4-31B, one call per case), then keep a case if
     4. the injury is musculoskeletal
     5. the injury is on one side or on the midline (bilateral injuries are removed)
     The same call also labels diagnosis, avatar region, sport, age, sex, onset and treatment,
     which the later steps use.

Output: cases_3k.csv   (one row per kept case; input of 03_case_linking/map_cases*.py)
        filter_log.csv (every candidate with the filter that removed it)

    python filter_candidates.py --rules-only          # step A only, no GPU needed
    python filter_candidates.py --limit 20            # quick test of the LLM step
    python filter_candidates.py                       # everything (resumes from filter_labels.jsonl)
"""
import argparse, csv, json, os, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "02_3d_clicks_reading"))
from pubmed_sports_cases import linked            # sport + injury event in one sentence

csv.field_size_limit(10**9)
MIN_CHARS = 600
MODEL = "gemma4-31b"
LABELS_JSONL = "filter_labels.jsonl"

EXAM = re.compile(r"which of the following|most likely (?:diagnosis|cause|explanation)|next (?:best )?step in|"
                  r"most appropriate (?:next|treatment|management)|\bUSMLE\b|\n\s*\(?[A-E][).]\s", re.I)

REGIONS = ["head", "neck", "back", "upper arm", "lower arm", "hand", "thigh", "knee", "calf", "foot"]
SPORT_GROUPS = ["soccer/football", "other football codes", "running/track", "basketball", "bat-and-ball",
                "other team sports", "combat sports", "gymnastics/dance", "winter sports", "water sports",
                "racket sports", "cycling", "other", "unspecified"]

PROMPT = """You will read a medical case report. Answer about the main patient and the main injury.

1. MUSCULOSKELETAL: yes if the main injury is to bones, joints, ligaments, tendons, muscles or nerves of the body
   wall or limbs (including spine injuries); no for internal organs, skin only, heart, eyes, teeth or illness.
2. SIDE: left / right / both / midline / not stated   (both = the same injury on both sides)
3. DIAGNOSIS: the final diagnosis in a few words.
4. REGION: one of {regions}
5. SPORT: the sport during which it happened (or unspecified).
6. SPORT_GROUP: one of {groups}
7. AGE: age in years (a number, or unknown).
8. SEX: M / F / unknown
9. ONSET: acute / overuse/chronic
10. TREATMENT: surgical / conservative / not stated

Case report:
{case}

Answer in exactly this format:
MUSCULOSKELETAL: <yes or no>
SIDE: <...>
DIAGNOSIS: <...>
REGION: <...>
SPORT: <...>
SPORT_GROUP: <...>
AGE: <...>
SEX: <...>
ONSET: <...>
TREATMENT: <...>"""


def load_candidates():
    """All three sources in one list with the same columns."""
    rows = []
    for r in csv.DictReader(open("pubmed_sports_candidates.csv", encoding="utf-8")):
        text = r.get("case_text") or r.get("abstract") or ""
        rows.append(dict(patient_uid=f"{r['pmid']}-1", source_type="pubmed_case_report", PMID=r["pmid"],
                         title=r.get("title", ""), patient=text))
    for r in csv.DictReader(open("pmc_sports.csv", encoding="utf-8")):
        rows.append(dict(patient_uid=r["patient_uid"], source_type="pmc_case_report", PMID=r.get("PMID", ""),
                         title=r.get("title", ""), patient=r.get("patient", "")))
    for r in csv.DictReader(open("open_patients_sports.csv", encoding="utf-8")):
        kind = "usmle_question" if "usmle" in r.get("source", "").lower() else "trec_topic"
        rows.append(dict(patient_uid=r["_id"], source_type=kind, PMID="", title="", patient=r.get("patient", "")))
    return rows


def rule_filter(r):
    """Return the name of the first rule the case fails, or '' if it passes all."""
    t = r["patient"]
    if not linked(f"{r['title']}. {t}"): return "no sport + injury sentence"
    if r["source_type"] == "usmle_question" or EXAM.search(t): return "exam vignette"
    if len(t) < MIN_CHARS: return f"shorter than {MIN_CHARS} characters"
    return ""


def field(text, name):
    hits = re.findall(rf"\**\s*{name}\s*\**\s*:\s*\**\s*(.*)", text, re.I)
    return hits[-1].strip().strip("*").strip() if hits else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()

    cands = load_candidates()
    print("candidates:", len(cands), dict(Counter(r["source_type"] for r in cands)))
    log, passed = [], []
    for r in cands:
        why = rule_filter(r)
        log.append(dict(patient_uid=r["patient_uid"], source_type=r["source_type"], removed_by=why or ""))
        if not why: passed.append(r)
    print("after rules:", len(passed), dict(Counter(x["removed_by"] for x in log if x["removed_by"])))
    if a.rules_only:
        write(log, "filter_log.csv"); return

    done = {}
    if os.path.exists(LABELS_JSONL):
        for line in open(LABELS_JSONL, encoding="utf-8"):
            j = json.loads(line); done[j["patient_uid"]] = j
    todo = [r for r in passed if r["patient_uid"] not in done][: a.limit or None]
    if todo:
        import step1_3d_llm as S
        S.load(a.model)
        with open(LABELS_JSONL, "a", encoding="utf-8") as f:
            for i, r in enumerate(todo, 1):
                out = S.final_part(S.generate(a.model, PROMPT.format(
                    regions=", ".join(REGIONS), groups=", ".join(SPORT_GROUPS), case=r["patient"][:6000])))
                j = {"patient_uid": r["patient_uid"], "raw": out}
                for k in ["MUSCULOSKELETAL", "SIDE", "DIAGNOSIS", "REGION", "SPORT", "SPORT_GROUP", "AGE", "SEX",
                          "ONSET", "TREATMENT"]:
                    j[k.lower()] = field(out, k)
                f.write(json.dumps(j) + "\n"); f.flush(); done[r["patient_uid"]] = j
                if i % 50 == 0: print(f"  labelled {i}/{len(todo)}")
        S.unload()

    kept, why_llm = [], Counter()
    logd = {x["patient_uid"]: x for x in log}
    for r in passed:
        j = done.get(r["patient_uid"])
        if not j: why_llm["not labelled yet"] += 1; continue
        side = j["side"].lower()
        if not j["musculoskeletal"].lower().startswith("y"): reason = "not musculoskeletal"
        elif side.startswith("both") or "bilateral" in side: reason = "bilateral"
        elif j["region"].lower() not in REGIONS: reason = "region not on the avatar"
        else: reason = ""
        logd[r["patient_uid"]]["removed_by"] = reason
        if reason: why_llm[reason] += 1; continue
        kept.append(dict(r, diagnosis=j["diagnosis"], avatar_region=j["region"].lower(),
                         side=side if side in ("left", "right", "midline") else "not stated",
                         sport=j["sport"], sport_group=j["sport_group"], age_years=j["age"], gender=j["sex"],
                         onset=j["onset"], treatment=j["treatment"]))
    print("removed by LLM labels:", dict(why_llm))
    print("kept (cases_3k.csv):", len(kept), dict(Counter(r["source_type"] for r in kept)))
    write(kept, "cases_3k.csv"); write(log, "filter_log.csv")


def write(rows, path):
    if not rows: return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", path, len(rows))


if __name__ == "__main__":
    main()
