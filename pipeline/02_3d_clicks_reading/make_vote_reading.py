"""
Majority vote of 3 LLM readings of the 3D click (no new model runs: uses the readings already in
step1_3d_readings.csv):  gpt-oss-120b (BODY) + Phi-4 (FEW) + R1-Distill-Qwen-32B (FEW).

Per click: each answer's BODY PART -> body region by keywords; the region named by most readers wins
(tie: the first reader, gpt-oss-120b); its wording is kept. SIDE = majority of the three sides.
Unfinished answers (thinking cut off) do not vote.

Adds 60 rows with model "vote3", variant "FEW" to step1_3d_readings.csv (a backup is written first),
so the chat script can use it:   python chat_benchmark.py --doctor medgemma-27b --reader vote3 ...

    python make_vote_reading.py          # make the vote rows and print how often they are correct
"""
import csv, os, re, shutil, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ─── EDIT THESE PATHS FOR YOUR SERVER ────────────────────────────────
READER_CSV = "step1_3d_readings_v2.csv"
BENCH_CSV  = "benchmark_100_single_turn.csv"
# ─────────────────────────────────────────────────────────────────────
READERS = [("gpt-oss-120b", "BODY"), ("phi4-14b", "FEW"), ("r1-qwen-32b", "FEW")]
NAME = "vote3"
# Other set:  python make_vote_reading.py --readers gpt-oss-120b:FEW phi4-14b:FEW r1-qwen-32b:FEW --name vote3few
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--readers", nargs=3, default=None, help="model:VARIANT x3, first one wins ties")
_ap.add_argument("--name", default=None)
_a, _ = _ap.parse_known_args()
if _a.readers: READERS = [tuple(x.split(":")) for x in _a.readers]
if _a.name: NAME = _a.name

REGION = [("knee", r"knee|patell"), ("ankle", r"ankle|malleol|heel|achilles"), ("foot", r"foot|toe|arch"),
          ("shin", r"shin|calf|lower leg|tibia"), ("hip", r"hip|groin|buttock|pelvi"), ("thigh", r"thigh|hamstring"),
          ("shoulder", r"shoulder|clavic|collarbone|acromi|scapul"), ("elbow", r"elbow"), ("wrist", r"wrist|forearm"),
          ("hand", r"hand|finger|thumb|palm|knuckle"), ("arm", r"upper arm|bicep|tricep|\barm\b"),
          ("neck", r"neck|cervical"), ("head", r"head|face|jaw|eye|nose|cheek|chin|orbit"),
          ("back", r"back|spine|lumbar|thoracic")]

def region(text):
    t = text.lower()
    return next((n for n, p in REGION if re.search(p, t)), "")

def side(text):
    t = text.lower()
    l, r = bool(re.search(r"\bleft\b", t)), bool(re.search(r"\bright\b", t))
    return "left" if l and not r else "right" if r and not l else "middle"

def finished(model, t):
    if "gpt-oss" in model: return bool(re.search(r"assistantfinal|final<\|message\|>", t))
    if model.startswith("r1-") or model.startswith("qwen3") or model == "phi4-reasoning": return "</think>" in t
    return True

def field(t, name):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    if "</think>" in t: t = t.split("</think>")[-1]
    m = list(re.finditer(r"assistantfinal|final<\|message\|>", t))
    t = t[m[-1].end():] if m else t
    h = re.findall(rf"\**\s*{name}\s*\**\s*:\s*\**\s*(.*)", t, re.I)
    return h[-1].strip().strip("*").strip() if h else ""

def main():
    csv.field_size_limit(10**9)
    rows = list(csv.DictReader(open(READER_CSV, encoding="utf-8")))
    fields = list(rows[0].keys())
    if any(r["model"] == NAME for r in rows):
        print(f"{NAME} rows already in {READER_CSV}; delete them first to remake"); rows_v = [r for r in rows if r["model"] == NAME]
    else:
        got = {}
        for r in rows:
            k = (r["model"], r["variant"])
            if k in READERS:
                ok = finished(r["model"], r["response"])
                got.setdefault(r["screenshot_file"], {})[k] = (field(r["response"], "BODY PART") if ok else "",
                                                             field(r["response"], "SIDE") if ok else "")
        base = {r["screenshot_file"]: r for r in rows if (r["model"], r["variant"]) == READERS[0]}
        missing = [k for k in READERS if not any(k in g for g in got.values())]
        if missing: sys.exit(f"Missing readings for {missing} in {READER_CSV}")
        rows_v = []
        for f, g in got.items():
            votes = [(k, *g[k]) for k in READERS if k in g and g[k][0]]
            if votes:
                top = Counter(region(bp) for _, bp, _ in votes).most_common()
                best = [reg for reg, n in top if n == top[0][1]]
                order = [region(bp) for _, bp, _ in votes]
                win = next(reg for reg in order if reg in best)       # tie -> earliest reader in READERS
                bp = next(b for _, b, _ in votes if region(b) == win)
                sd = Counter(side(s) for _, _, s in votes).most_common(1)[0][0]
            else:
                bp, sd = "", ""
            b = base.get(f, {})
            rows_v.append({**{k: b.get(k, "") for k in fields}, "model": NAME, "variant": "FEW", "screenshot_file": f,
                           "body_part": bp, "side": sd, "surface": "",
                           "reasoning": "majority of " + " / ".join(f"{m}:{v}" for m, v in READERS),
                           "response": f"BODY PART: {bp}\nSIDE: {sd}", "seconds": 0})
        shutil.copy(READER_CSV, READER_CSV + f".before_{NAME}.bak")
        with open(READER_CSV, "a", newline="", encoding="utf-8") as fo:
            w = csv.DictWriter(fo, fieldnames=fields)
            w.writerows(rows_v)
        print(f"Added {len(rows_v)} {NAME} rows to {READER_CSV} (backup: .before_{NAME}.bak)")
    # how often correct (same keyword scoring as step1_3d_llm.py, 100 cases)
    from step1_3d_llm import score
    cases = list(csv.DictReader(open(BENCH_CSV, encoding="utf-8-sig")))
    bp = {r["screenshot_file"]: r["body_part"] for r in rows_v}; sd = {r["screenshot_file"]: r["side"] for r in rows_v}
    p, s, both = score(cases, bp, sd)
    print(f"{NAME} location: body part {p}%, side {s}%, BOTH {both}%  (100 cases)")

if __name__ == "__main__":
    main()
