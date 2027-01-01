"""
Annotator B (rules): map each case to ONE avatar click point from its diagnosis words, with no model.
Same output columns as map_cases.py, so the two annotators can be compared case by case.

  spot  : first matching keyword rule within the case's avatar region (diagnosis text, then case text);
          no rule matched -> the region's default spot (rule = "default", flagged for checking)
  side  : the side label if left/right; otherwise "left"/"right" read from the case text near the body part;
          otherwise random (fixed seed); middle spots -> middle
  drop  : study abstracts with no individual patient (BACKGROUND/PURPOSE ... METHODS ...)

    python map_cases_rules.py            -> case_points_rules.csv
"""
import csv, random, re, sys
from collections import Counter

CASES_CSV  = sys.argv[1] if len(sys.argv) > 1 else "cases_3k.csv"
CLICKS_CSV = sys.argv[2] if len(sys.argv) > 2 else "clicks_3d_130.csv"
OUT_CSV    = sys.argv[3] if len(sys.argv) > 3 else "case_points_rules.csv"
SEED = 2026

R = {  # avatar_region -> ordered (regex, spot); first hit wins; last entry = default
 "knee": [
  (r"\bacl\b|anterior cruciate|arthrofibrosis|cyclops", "knee_front"),
  (r"biceps femoris|anterolateral ligament", "knee_outer"),
  (r"patellar tend|patella tend|jumper|osgood|sinding|tibial tubercle|tibial tuberosity|infrapatellar|patellar ligament", "below_kneecap"),
  (r"quadriceps tendon|quadriceps rupture|suprapatellar", "above_kneecap"),
  (r"fibular head|proximal tibiofibular|peroneal nerve|common fibular nerve", "knee_outer_below"),
  (r"medial menisc|medial collateral|\bmcl\b|pes anserin|medial plica|medial femoral condyle|medial tibial plateau|medial patellofemoral|\bmpfl\b|saphenous|medial knee", "knee_inner"),
  (r"lateral menisc|lateral collateral|\blcl\b|iliotibial|posterolateral|lateral femoral condyle|lateral tibial plateau|popliteus|discoid|lateral knee", "knee_outer"),
  (r"baker|popliteal|posterior cruciate|\bpcl\b|fabella|posterior knee", "knee_back"),
  (r".", "knee_front")],
 "foot": [
  (r"extensor digitorum|extensor hallucis|tibialis anterior", "ankle_front"),
  (r"achilles", "achilles"),
  (r"plantar fasci|heel pad|calcaneal stress|calcaneus stress|sever|heel spur|plantar heel", "heel_bottom"),
  (r"haglund|retrocalcaneal|posterior ankle impingement|os trigonum|flexor hallucis|posteromedial talar|posterior talar|calcane", "heel_back"),
  (r"posteromedial (ankle|tibiotalar)|medial malleol|deltoid ligament|tarsal tunnel|posterior tibial tendon|tibialis posterior|medial ankle", "ankle_inner"),
  (r"navicular|kohler|köhler", "arch_inner"),
  (r"fifth metatarsal|5th metatarsal|jones|cuboid|base of the fifth", "foot_outer_edge"),
  (r"hallux|big toe|first metatarsophalangeal|turf toe|sesamoid|bunion|\btoe", "big_toe"),
  (r"metatars|morton|freiberg", "forefoot_top"),
  (r"lisfranc|midfoot|cuneiform|tarsometatarsal|dorsal foot", "foot_top"),
  (r"osteochondral|talar dome|\bocl\b|syndesmo|high ankle|anterior ankle|anterior impingement|tibialis anterior|talus|talar|pilon|bimalleolar|trimalleolar", "ankle_front"),
  (r"lateral malleol|talofibular|calcaneofibular|peroneal|peroneus|lateral ankle|inversion|ankle sprain|ankle", "ankle_outer"),
  (r".", "foot_top")],
 "thigh": [
  (r"posterior hip", "gluteal"),
  (r"femoral neck|femoroacetabular|acetabul|\blabr|hip labr|hip arthroscop|\bfai\b|iliopsoas|anterior (superior|inferior) iliac|\basis\b|\baiis\b|sartorius", "hip_front"),
  (r"sciatic", "buttock_low"),
  (r"proximal hamstring|ischial|ischium|hamstring avulsion|ischiofemoral", "buttock_low"),
  (r"hamstring|biceps femoris|semitendinosus|semimembranosus|posterior thigh", "thigh_back"),
  (r"pubic|symphys|osteitis pubis", "pubic_center"),
  (r"adductor|groin|gracilis|obturator|sports hernia|athletic pubalgia|inguinal|inner thigh", "groin_inner"),
  (r"gluteus|gluteal|piriformis|buttock", "gluteal"),
  (r"sacroiliac", "sacroiliac"),
  (r"greater trochanter|trochanteric|hip abductor|hip pointer|iliac crest|lateral hip", "hip_outer"),
  (r"iliotibial|it band|vastus lateralis|tensor fasci|lateral thigh", "thigh_outer"),
  (r"quadriceps|rectus femoris|thigh|myositis ossificans|vastus|femoral shaft|femur|femoral stress", "thigh_front"),
  (r".", "hip_front")],
 "calf": [
  (r"medial gastrocnemius|medial head|tennis leg|plantaris", "calf_inner"),
  (r"gastrocnemius|soleus|calf", "calf_back"),
  (r"fibula|fibular|peroneal|lateral compartment", "calf_outer"),
  (r"medial tibial stress|shin splint|posterior tibial|medial tibia|posteromedial tibia", "shin_inner"),
  (r".", "shin_front")],
 "upper arm": [
  (r"first rib", "collarbone_inner"),
  (r"subscapularis", "shoulder_front"),
  (r"sternoclavicular|medial clavic", "collarbone_inner"),
  (r"lateral clavic|acromioclavicular|\bac joint|\bac separation|distal clavic|os acromiale|coracoclavicular", "shoulder_top"),
  (r"clavic", "clavicle_mid"),
  (r"\bscapul|suprascapular|infraspinatus|winging|scapulothoracic", "shoulder_blade"),
  (r"posterior labr|posterior instability|posterior dislocation|posterior shoulder|teres|quadrilateral|latissimus", "shoulder_back"),
  (r"\blabr|bankart|hill.sachs|glenoid|anterior (shoulder )?dislocation|shoulder dislocation|instability|lesser tuberosity", "shoulder_front"),
  (r"triceps", "upperarm_back"),
  (r"(?<!gleno)humer|deltoid|axillary nerve|radial nerve", "upperarm_mid"),
  (r"biceps|pectoralis|\bpec\b", "upperarm_front"),
  (r"rotator cuff|supraspinatus|subacromial|impingement|subdeltoid", "shoulder_outer"),
  (r".", "shoulder_front")],
 "lower arm": [
  (r"distal biceps|biceps tendon", "elbow_front"),
  (r"medial epicondyl|ulnar collateral|\bucl\b|golfer|ulnar nerve|cubital tunnel|little league elbow|medial elbow|flexor.pronator|thrower", "elbow_inner"),
  (r"lateral epicondyl|tennis elbow|radial head|capitell|lateral elbow|panner", "elbow_outer"),
  (r"olecranon|triceps|posterior elbow|valgus extension|posteromedial impingement|elbow dislocation", "elbow_back"),
  (r"scaphoid|de quervain|snuffbox|radial styloid|intersection syndrome", "wrist_thumb"),
  (r"distal radius|wrist|tfcc|triangular fibro|hamate|lunate|extensor carpi ulnaris|carpal|kienb|gymnast", "wrist"),
  (r"distal forearm|distal ulna", "forearm_lower"),
  (r"forearm|radius|ulna|radial shaft", "forearm_upper"),
  (r".", "elbow_outer")],
 "hand": [
  (r"thumb|gamekeeper|skier|bennett|first metacarpal|1st metacarpal", "thumb"),
  (r"little finger|fifth finger|small finger|boxer|fifth metacarpal|5th metacarpal", "little_finger"),
  (r"ring finger|fourth finger|jersey finger", "ring_finger"),
  (r"finger|phalan|mallet|pulley|boutonni|\bpip\b|\bdip\b|index|middle finger", "middle_finger"),
  (r".", "hand_back_center")],
 "back": [
  (r"sacroiliac|\bsi joint", "sacroiliac"),
  (r"\brib|intercostal|serratus", "rib_side"),
  (r"thoracic|scheuermann|\bt\d+\b", "mid_back"),
  (r"paraspinal|quadratus lumborum|erector|lumbar strain|muscle strain", "lower_back"),
  (r".", "lower_back_center")],
 "neck": [
  (r"stinger|burner|brachial plexus|trapezius", "neck_base"),
  (r"\bc1\b|\bc2\b|atlant|odontoid|occipitocervical", "neck_upper_back"),
  (r".", "neck_mid_back")],
 "head": [
  (r"orbit|\beye|globe|ocular|retina|hyphema", "eye"),
  (r"nasal|\bnose", "nose"),
  (r"chin|symphyseal mandib", "jaw_chin"),
  (r"mandib|\bjaw|temporomandibular|\btmj|zygom", "jaw"),
  (r"occipit|back of the head", "head_back"),
  (r".", "forehead")],
}
MIDDLE = {"pubic_center", "lower_back_center", "mid_back", "upper_back_center", "neck_mid_back", "neck_upper_back",
          "forehead", "head_back", "nose", "jaw_chin"}
STUDY = re.compile(r"^\s*(background|purpose|objective|object|introduction|aims?|context|study design|hypothesis)\b", re.I)
METHODS = re.compile(r"\b(methods?|we (reviewed|evaluated|studied|enrolled|analy[sz]ed|retrospectively))\b", re.I)
MULTI = re.compile(r"\b(two|three|four|five|six|seven|eight|nine|ten|\d+) (cases|patients|athletes|players)\b", re.I)
REGION_WORDS = {"knee": "knee|patell|menisc", "foot": "ankle|foot|heel|toe|achilles|malleol", "thigh": "hip|thigh|groin|hamstring|buttock|pelvi",
  "calf": "calf|leg|shin|tibia|fibula", "upper arm": "shoulder|arm|clavic|humer", "lower arm": "elbow|forearm|wrist|radius|ulna",
  "hand": "hand|finger|thumb|metacarp", "back": "back|lumbar|flank|rib", "neck": "neck|shoulder", "head": "eye|orbit|jaw|cheek|face|head"}

def spot_key(fname):
    s = fname[:-4].split("__")[1]
    if s == "neck_base_side": return "neck_base"
    for suf in ("_left", "_right"):
        if s.endswith(suf) and s[: -len(suf)] in {sp for rules in R.values() for _, sp in rules}: return s[: -len(suf)]
    return s

def point_table():
    tab = {}
    for r in csv.DictReader(open(CLICKS_CSV, encoding="utf-8")):
        k = spot_key(r["screenshot_file"]); b, s = r["screenshot_file"][:-4].split("__"); hit = r["bone"]
        sd = ("left" if (b.endswith("_l") or s.endswith("_left") or hit.endswith("_l")) else
              "right" if (b.endswith("_r") or s.endswith("_right") or hit.endswith("_r")) else "middle")
        if k in MIDDLE: sd = "middle"
        tab.setdefault((k, sd), r["screenshot_file"])
    return tab

def text_side(text, region):
    """left/right named next to this body part in the text (ignores 'right-handed', 'right hand dominant')."""
    t = re.sub(r"\b(left|right)[- ]hand(ed| dominant)|\b(left|right)[- ]handed|\bright[- ]sided? (heart|bundle)|all right|right away", " ", text.lower())
    near = re.findall(rf"\b(left|right)\b\W+(?:\w+\W+){{0,3}}?(?:{REGION_WORDS[region]})", t)
    c = Counter(near)
    if c and (len(c) == 1 or c.most_common(2)[0][1] > c.most_common(2)[1][1]): return c.most_common(1)[0][0]
    return ""

def main():
    csv.field_size_limit(10**9)
    tab = point_table(); out = []
    for c in csv.DictReader(open(CASES_CSV, encoding="utf-8")):
        txt, dx, reg = c["patient"], c["diagnosis"].lower(), c["avatar_region"]
        row = dict(patient_uid=c["patient_uid"], mapper="rules", diagnosis=c["diagnosis"], avatar_region=reg, side_label=c["side"])
        if STUDY.search(txt) and METHODS.search(txt):
            out.append(dict(row, patient="none", note="dropped: no single patient")); continue
        rules = R[reg]
        spot, rule = None, "default"
        for rx, sp in rules[:-1]:                         # diagnosis words first
            if re.search(rx, dx): spot, rule = sp, "diagnosis"; break
        if not spot:
            for rx, sp in rules[:-1]:                     # then the first 1500 characters of the case
                if re.search(rx, txt[:1500].lower()): spot, rule = sp, "case text"; break
        spot = spot or rules[-1][1]
        if spot in MIDDLE: side, src = "middle", "middle"
        elif c["side"] in ("left", "right"): side, src = c["side"], "text"
        else:
            side = text_side(txt, reg)
            if side: src = "text"
            else: side, src = random.Random(f"{SEED}-{c['patient_uid']}").choice(["left", "right"]), "random"
        pf = tab.get((spot, side), "")
        out.append(dict(row, patient="several" if MULTI.search(txt[:600]) else "one", spot=spot, rule=rule,
                        side_said=side if src == "text" else ("middle" if src == "middle" else "not stated"),
                        point_file=pf, side_source=src, note="" if pf else "no point for this side"))
    fields = ["patient_uid", "mapper", "patient", "spot", "rule", "side_said", "point_file", "side_source", "note",
              "diagnosis", "avatar_region", "side_label"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(out)
    kept = [r for r in out if r.get("point_file")]
    print(f"cases {len(out)} | kept {len(kept)} | dropped {len(out) - len(kept)}")
    print("spot found by:", dict(Counter(r["rule"] for r in kept)))
    print("side source:", dict(Counter(r["side_source"] for r in kept)))
    print("patients:", dict(Counter(r["patient"] for r in kept)))
    print("points used:", len({r["point_file"] for r in kept}), "of 130")

if __name__ == "__main__":
    main()
