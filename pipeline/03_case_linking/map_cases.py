"""
Step 1a: match each case to ONE avatar click point (one patient, one click).

For every case in cases_3k.csv an LLM reads the case text and answers:
  PATIENT: one / several / none   (several -> we use the FIRST patient; none = a study, no single patient -> dropped)
  SPOT:    one name from the spot list below (where this patient would click), or NONE
  SIDE:    left / right / middle / not stated
Then the code picks the click point (row of clicks_3d_130.csv) for that spot and side:
  side stated in the text -> that side   (side_source = text)
  not stated, arm or leg  -> random side, fixed seed (side_source = random)
  middle spot (back, neck, head, pubic...) -> the middle point (side_source = middle)

    python map_cases.py --limit 5            # quick test on 5 cases
    python map_cases.py                      # all cases (resumes: cases already answered are skipped)
    python map_cases.py --model phi4-14b     # another mapper model

Output: case_points.csv  (one row per case: answer + chosen point + side_source)
"""
import argparse, csv, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step1_3d_llm as S

# ─── EDIT THESE PATHS FOR YOUR SERVER ────────────────────────────────
CASES_CSV  = "cases_2k.csv"   # 2,235 cases: one patient + spot found by a rule (cases_3k.csv = all 2,698)
CLICKS_CSV = "clicks_3d_130.csv"
OUT_CSV    = "case_points.csv"
BENCH_CSV  = "benchmark_100_single_turn.csv"   # --bench: check the mapper on the 100 cases whose spot we know
# ─────────────────────────────────────────────────────────────────────
SEED = 2026
MAX_CHARS = 6000          # long PMC reports are cut here (the presenting complaint is near the start)

SPOTS = {  # spot key -> plain name shown to the LLM  (keys match the click file names)
 "knee_front": "knee, front (kneecap)", "knee_back": "knee, back", "knee_inner": "knee, inner side", "knee_outer": "knee, outer side",
 "above_kneecap": "just above the kneecap (quadriceps tendon)", "below_kneecap": "just below the kneecap (patellar tendon, tibial tubercle)",
 "knee_outer_below": "outer knee just below the joint (fibular head)",
 "thigh_front": "thigh, front", "thigh_back": "thigh, back (hamstring)", "thigh_outer": "thigh, outer side (IT band)",
 "groin_inner": "groin / inner thigh (adductor)", "hip_front": "hip, front", "hip_outer": "hip, outer side",
 "buttock_low": "lower buttock / sitting bone", "gluteal": "upper outer buttock (gluteal)", "pubic_center": "front of the pelvis, pubic bone",
 "calf_back": "calf, back", "calf_inner": "calf, inner side", "calf_outer": "lower leg, outer side (fibula)",
 "shin_front": "shin, front (tibia)", "shin_inner": "shin, inner edge (lower tibia)",
 "ankle_front": "ankle, front", "ankle_inner": "ankle, inner side (medial malleolus)", "ankle_outer": "ankle, outer side (lateral ankle ligaments)",
 "achilles": "Achilles tendon", "heel_back": "back of the heel", "heel_bottom": "underside of the heel (plantar)",
 "foot_top": "top of the foot (midfoot)", "forefoot_top": "top of the forefoot near the toes (metatarsals)",
 "foot_outer_edge": "outer edge of the foot (5th metatarsal)", "arch_inner": "inner arch of the foot (navicular)", "big_toe": "big toe / ball of the foot",
 "shoulder_front": "shoulder, front", "shoulder_back": "shoulder, back", "shoulder_top": "top of the shoulder (AC joint)",
 "shoulder_outer": "shoulder, outer side (deltoid)", "collarbone_inner": "collarbone, inner end", "clavicle_mid": "collarbone, middle",
 "shoulder_blade": "shoulder blade (scapula)", "upperarm_front": "upper arm, front (biceps)", "upperarm_back": "upper arm, back (triceps)",
 "upperarm_mid": "upper arm, outer side (humerus)",
 "elbow_front": "elbow, front crease (distal biceps)", "elbow_back": "elbow, back (olecranon)", "elbow_inner": "elbow, inner side (medial)",
 "elbow_outer": "elbow, outer side (lateral)", "forearm_upper": "forearm, upper part", "forearm_lower": "forearm, lower part near the wrist",
 "wrist": "wrist, back", "wrist_thumb": "wrist, thumb side (scaphoid)",
 "hand_back_center": "back of the hand", "thumb": "thumb", "middle_finger": "middle / index finger", "ring_finger": "ring finger",
 "little_finger": "little finger",
 "lower_back": "lower back, one side", "lower_back_center": "lower back, centre (lumbar spine)", "sacroiliac": "low-back dimple (sacroiliac joint)",
 "mid_back": "mid back (thoracic spine)", "upper_back_center": "upper back, between the shoulder blades", "rib_side": "side of the back over the ribs",
 "neck_mid_back": "back of the neck, middle (cervical spine)", "neck_upper_back": "back of the neck, upper part", "neck_base": "base of the neck, side",
 "forehead": "forehead", "head_back": "back of the head", "eye": "around the eye", "nose": "nose", "jaw": "side of the jaw", "jaw_chin": "chin",
}
MIDDLE = {"pubic_center", "lower_back_center", "mid_back", "upper_back_center", "neck_mid_back", "neck_upper_back",
          "forehead", "head_back", "nose", "jaw_chin"}

PROMPT = """You will read a medical case report about a sports injury. We will simulate this patient on a 3D body model, where the patient makes ONE click on the spot that hurts most.

Answer four things:
1. PATIENT: does the text describe one individual patient? Answer "one", "several" (two or more patients described one after another: then use ONLY THE FIRST patient for everything below), or "none" (a study, review or series with no individual patient described).
2. SPOT: where would this patient click? Choose exactly ONE spot name from the list (copy the name exactly). Use the patient's main complaint, i.e. the place of the final diagnosis. If no spot fits, answer NONE.
3. SIDE: the person's "left" or "right" if the text says it, "middle" if the spot is on the midline (spine, neck, head, pubic bone), otherwise "not stated". Do not guess a side.
4. COMPLAINT: the main complaint in a few words.

Spot list:
{spots}

Answer in exactly this format:
PATIENT: <one / several / none>
SPOT: <spot name from the list, or NONE>
SIDE: <left / right / middle / not stated>
COMPLAINT: <a few words>

Case report:
{case}"""

def spot_key(fname):
    s = fname[:-4].split("__")[1]
    if s == "neck_base_side": return "neck_base"
    for suf in ("_left", "_right"):
        if s.endswith(suf) and s[: -len(suf)] in SPOTS: return s[: -len(suf)]
    return s

def point_table():
    """(spot, side) -> click file; the first (oldest) click wins when a spot was clicked twice."""
    tab = {}
    for r in csv.DictReader(open(CLICKS_CSV, encoding="utf-8")):
        k = spot_key(r["screenshot_file"]); b, s = r["screenshot_file"][:-4].split("__")
        hit = r["bone"]                          # e.g. neck__neck_base_side was clicked on clavicle_r
        sd = ("left" if (b.endswith("_l") or s.endswith("_left") or hit.endswith("_l")) else
              "right" if (b.endswith("_r") or s.endswith("_right") or hit.endswith("_r")) else "middle")
        if k in MIDDLE: sd = "middle"
        tab.setdefault((k, sd), r["screenshot_file"])
    return tab

def choose(spot_name, side, uid, tab):
    name2key = {v.lower(): k for k, v in SPOTS.items()}
    nm = spot_name.lower().strip().strip('"').strip("-").strip()
    k = name2key.get(nm)
    if not k:                                   # small copy differences ("knee inner side" etc.)
        import difflib
        m = difflib.get_close_matches(nm, list(name2key), n=1, cutoff=0.8); k = name2key[m[0]] if m else None
    if not k: return "", "", "spot not in list"
    if k in MIDDLE: return tab.get((k, "middle"), ""), "middle", ""
    side = side.lower()
    if side in ("left", "right"): src = "text"
    else:
        side = random.Random(f"{SEED}-{uid}").choice(["left", "right"]); src = "random"
    return tab.get((k, side), ""), src, "" if tab.get((k, side)) else "no point for this side"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-oss-120b"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bench", action="store_true", help="map the 100 benchmark cases and compare with their known spot")
    a = ap.parse_args()
    csv.field_size_limit(10**9)
    global OUT_CSV
    if a.bench:
        OUT_CSV = OUT_CSV.replace(".csv", "_bench.csv")
        cases = [dict(r, patient=r["source_case_text"], diagnosis=r["hidden_diagnosis"], avatar_region=r["body_region"],
                      true_point=r["screenshot_file"]) for r in csv.DictReader(open(BENCH_CSV, encoding="utf-8-sig"))]
    else:
        cases = list(csv.DictReader(open(CASES_CSV, encoding="utf-8")))
    if a.limit: cases = cases[: a.limit]
    tab = point_table(); spots = "\n".join(f"- {v}" for v in SPOTS.values())
    done = set()
    if os.path.exists(OUT_CSV):
        done = {r["patient_uid"] for r in csv.DictReader(open(OUT_CSV, encoding="utf-8")) if r["mapper"] == a.model}
    todo = [c for c in cases if c["patient_uid"] not in done]
    print(f"{len(todo)} cases to map ({len(done)} already done) with {a.model}")
    if not todo: return
    fields = ["patient_uid", "mapper", "patient", "spot", "side_said", "complaint", "point_file", "side_source", "note",
              "diagnosis", "avatar_region", "side_label", "true_point", "response"]
    new = not os.path.exists(OUT_CSV)
    S.load(a.model)
    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new: w.writeheader()
        for i, c in enumerate(todo, 1):
            out = S.generate(a.model, PROMPT.format(spots=spots, case=c["patient"][:MAX_CHARS]))
            g = lambda k: S.field(out, k)
            pat, spot, side = g("PATIENT").lower(), g("SPOT"), g("SIDE")
            if pat.startswith("none") or spot.upper().startswith("NONE"):
                pf, src, note = "", "", "dropped: " + ("no single patient" if pat.startswith("none") else "no spot fits")
            else:
                pf, src, note = choose(spot, side, c["patient_uid"], tab)
            w.writerow({"patient_uid": c["patient_uid"], "mapper": a.model, "patient": pat, "spot": spot, "side_said": side,
                        "complaint": g("COMPLAINT"), "point_file": pf, "side_source": src, "note": note,
                        "diagnosis": c["diagnosis"], "avatar_region": c["avatar_region"], "side_label": c["side"], "true_point": c.get("true_point", ""), "response": out})
            f.flush()
            print(f"[{i}/{len(todo)}] {c['patient_uid']} | {c['diagnosis'][:40]} -> {pf or note} ({src})", flush=True)
    S.unload()
    rows = [r for r in csv.DictReader(open(OUT_CSV, encoding="utf-8")) if r["mapper"] == a.model]   # this mapper only
    kept = [r for r in rows if r["point_file"]]
    from collections import Counter
    print(f"\nmapped {len(rows)} | kept {len(kept)} | dropped {len(rows) - len(kept)}")
    print("side source:", dict(Counter(r["side_source"] for r in kept)))
    print("drop reasons:", dict(Counter(r["note"] for r in rows if not r["point_file"])))
    if a.bench:                                  # how often does the mapper pick the spot the benchmark used?
        sk = lambda f: spot_key(f) if f else ""
        same_spot = sum(sk(r["point_file"]) == sk(r["true_point"]) for r in rows)
        same_point = sum(r["point_file"] == r["true_point"] for r in rows)
        side_txt = [r for r in rows if r["side_source"] == "text"]
        side_ok = sum(("_l" in r["point_file"].split("__")[0]) == ("_l" in r["true_point"].split("__")[0]) for r in side_txt)
        print(f"BENCH CHECK on {len(rows)} cases: same spot {same_spot} | same spot AND side {same_point} | "
              f"side right when read from text {side_ok}/{len(side_txt)}")

if __name__ == "__main__":
    main()
