"""
Fresh location experiment on the 130 avatar points (no benchmark cases needed).

Truth for each point = the spot we meant to click (from its file name, e.g. calf_l__knee_inner -> knee, left).
A reading is correct when its BODY PART falls in the right body region (same keyword regions as the vote)
AND its SIDE is right. Boundary spots accept both neighbouring regions (e.g. "achilles" = ankle or shin).

The 12 points used as solved examples in FEW / RAWFEW / GUIDE prompts are left out of the score
(their twin on the other side is shown as an example, which would be a hint), so the score is on 118 points.

    python score_location_130.py                                   # every (model, variant) + a few votes
    python score_location_130.py --vote gpt-oss-120b:FEW phi4-14b:FEW r1-qwen-32b:FEW
"""
import argparse, csv, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_vote_reading import region, side, finished, field

# ─── EDIT THESE PATHS FOR YOUR SERVER ────────────────────────────────
READER_CSV = "step1_3d_readings_v2.csv"
CLICKS_CSV = "clicks_3d_130.csv"
# ─────────────────────────────────────────────────────────────────────
EXAMPLE_N = {"1", "6", "7", "10", "29", "25", "34", "36", "17", "19", "42", "43"}   # FEW examples and their twins

REG = {  # spot -> accepted body regions
 "knee_front": "knee", "knee_back": "knee", "knee_inner": "knee", "knee_outer": "knee",
 "above_kneecap": "knee thigh", "below_kneecap": "knee shin", "knee_outer_below": "knee shin",
 "thigh_front": "thigh", "thigh_back": "thigh knee", "thigh_outer": "thigh hip", "groin_inner": "hip thigh",
 "hip_front": "hip", "hip_outer": "hip", "buttock_low": "hip thigh", "gluteal": "hip", "pubic_center": "hip",
 "calf_back": "shin", "calf_inner": "shin", "calf_outer": "shin", "shin_front": "shin", "shin_inner": "shin",
 "ankle_front": "ankle", "ankle_inner": "ankle", "ankle_outer": "ankle", "achilles": "ankle shin",
 "heel_back": "ankle foot", "heel_bottom": "ankle foot", "foot_top": "foot", "foot_outer_edge": "foot",
 "arch_inner": "foot", "big_toe": "foot", "forefoot_top": "foot",
 "shoulder_front": "shoulder", "shoulder_back": "shoulder", "shoulder_top": "shoulder", "shoulder_outer": "shoulder arm",
 "collarbone_inner": "shoulder", "clavicle_mid": "shoulder", "shoulder_blade": "shoulder back",
 "upperarm_mid": "arm elbow", "upperarm_back": "arm shoulder", "upperarm_front": "arm",
 "elbow_back": "elbow", "elbow_front": "elbow", "elbow_inner": "elbow", "elbow_outer": "elbow",
 "forearm_upper": "wrist elbow", "forearm_lower": "wrist", "wrist": "wrist hand", "wrist_thumb": "wrist hand",
 "hand_back_center": "hand", "thumb": "hand", "middle_finger": "hand", "ring_finger": "hand", "little_finger": "hand",
 "lower_back": "back", "mid_back": "back", "upper_back_center": "back", "rib_side": "back", "sacroiliac": "back hip",
 "neck_mid_back": "neck", "neck_upper_back": "neck", "neck_base_side": "neck shoulder", "neck_base": "neck shoulder",
 "eye": "head", "jaw": "head", "jaw_chin": "head", "nose": "head", "forehead": "head", "head_back": "head",
}
def spot_key(s):
    for suf in ("_left", "_right", "_center"):
        if s.endswith(suf) and s[: -len(suf)] in REG: return s[: -len(suf)]
    return s

def truth(r):
    spot = r["screenshot_file"][:-4].split("__")[1]
    b = r["bone"]; reg = set(REG[spot_key(spot)].split())
    if spot.endswith("_left") or b.endswith("_l"): sd = "left"
    elif spot.endswith("_right") or b.endswith("_r"): sd = "right"
    else: sd = "middle"
    return reg, sd

def grade(pts, reading):
    """pts: clicks rows; reading: file -> (body_part, side). Returns % region, % side, % both."""
    R = S = B = 0
    for r in pts:
        reg, sd = truth(r); bp, s = reading.get(r["screenshot_file"], ("", ""))
        ok_r = region(bp) in reg; ok_s = side(s) == sd if s else False
        R += ok_r; S += ok_s; B += ok_r and ok_s
    n = len(pts); return round(100 * R / n), round(100 * S / n), round(100 * B / n)

def vote(readings, keys):
    out = {}
    for f in set().union(*[readings[k].keys() for k in keys]):
        vs = [readings[k][f] for k in keys if f in readings[k] and readings[k][f][0]]
        if not vs: continue
        top = Counter(region(b) for b, _ in vs).most_common(); best = [g for g, n in top if n == top[0][1]]
        win = next(region(b) for b, _ in vs if region(b) in best)
        out[f] = (next(b for b, _ in vs if region(b) == win), Counter(side(s) for _, s in vs).most_common(1)[0][0])
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--vote", nargs=3, action="append", default=[])
    a = ap.parse_args()
    csv.field_size_limit(10**9)
    clicks = list(csv.DictReader(open(CLICKS_CSV, encoding="utf-8")))
    pts = [r for r in clicks if r["n"] not in EXAMPLE_N]
    readings = defaultdict(dict)
    for r in csv.DictReader(open(READER_CSV, encoding="utf-8")):
        ok = finished(r["model"], r["response"])
        readings[(r["model"], r["variant"])][r["screenshot_file"]] = (
            field(r["response"], "BODY PART") if ok else "", field(r["response"], "SIDE") if ok else "")
    old = [r for r in pts if int(r["n"]) <= 60]; new = [r for r in pts if int(r["n"]) > 60]
    print(f"Scored on {len(pts)} points ({len(old)} old + {len(new)} new); % region / side / BOTH")
    print(f"{'reader':16s} {'variant':7s} {'answers':>7s}   {'ALL':>14s}   {'old 60':>14s}   {'new 70':>14s}")
    rows = []
    for k in sorted(readings):
        rows.append((k, readings[k]))
    votes = a.vote or []
    for v in votes:
        keys = [tuple(x.split(":")) for x in v]
        rows.append((("VOTE " + "+".join(x.split(":")[0] for x in v), keys[0][1] if len({k[1] for k in keys}) == 1 else "mix"),
                     vote(readings, keys)))
    for (m, var), rd in rows:
        g = lambda P: "{:3d} {:3d} {:3d}".format(*grade(P, rd))
        print(f"{m[:16]:16s} {var:7s} {len(rd):7d}   {g(pts):>14s}   {g(old):>14s}   {g(new):>14s}")

if __name__ == "__main__":
    main()
