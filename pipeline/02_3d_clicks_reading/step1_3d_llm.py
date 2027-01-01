"""
Step 1 with 3D data: can an LLM work out WHERE the patient clicked from the raw 3D click data,
with no hand-made anatomy rules?  (Like giving an LLM raw sensor/signal data + a data dictionary.)

Input per spot (from clicks_3d.csv, 60 spots logged in Unreal):
    bone, hit_point, hit_normal, bone_pos, actor_fwd, actor_right
The LLM gets these numbers + a short description of each field (no rules such as "top 18% = knee"),
and answers BODY PART, SIDE, SURFACE with its reasoning. We then score it against the true location
of the 100 benchmark cases, the same way as the screenshot readers (46%) and the rules (89%).

Two ways of giving the numbers ("variants"):
  RAW   room coordinates exactly as Unreal logged them, plus the avatar's front/left directions.
  BODY  the same numbers turned into the person's own frame (right / front / up) by plain geometry:
        where the click is relative to the bone's start joint, and which way the skin faces.
        No anatomy is added; the LLM still decides what the numbers mean.

Usage (on the server):
    python step1_3d_llm.py --list                                   # show the model list
    python step1_3d_llm.py --models qwen3-8b llama3.1-8b --limit 10 # pilot: first 10 spots
    python step1_3d_llm.py --models qwen3-8b                        # all 60 spots, both variants
    python step1_3d_llm.py --score                                  # score everything run so far
Output: step1_3d_readings.csv (one row per model x variant x spot). Safe to stop and restart.
Needs HF_TOKEN for gated models (Llama, Gemma):  export HF_TOKEN=hf_xxx
Use one GPU per run:  CUDA_VISIBLE_DEVICES=7 python step1_3d_llm.py ...
"""
import argparse, csv, math, os, re, sys, time

# ─── EDIT THESE PATHS FOR YOUR SERVER ────────────────────────────────
CLICKS_CSV = "clicks_3d_130.csv"
BENCH_CSV  = "benchmark_100_single_turn.csv"
OUT_CSV    = "step1_3d_readings_v2.csv"
# ─────────────────────────────────────────────────────────────────────

# name: (Hugging Face id, kind, max new tokens).  kind: "llm" = text model, "vlm" = Gemma-3 style
# image-text model used with text only.  Reasoning models need room to think, so more tokens.
# CHECK the exact ids on Hugging Face before running; newer versions can replace these in one line
# (e.g. Qwen/Qwen3.5-9B, Gemma 4, Ministral 3).
MODELS = {
    # Gemma (Google) + its medical versions
    "gemma3-4b":      ("google/gemma-3-4b-it",                       "vlm", 800),
    "gemma3-27b":     ("google/gemma-3-27b-it",                      "vlm", 800),
    "qwen3.8-27b":    ("Qwen/Qwen3.8-27B",                           "vlm", 8000),   # thinks first (<think>), needs new transformers
    "gemma4-31b":     ("google/gemma-4-31B-it",                      "vlm", 4000),   # needs transformers >= 5.5
    "medgemma-4b":    ("google/medgemma-4b-it",                      "vlm", 800),
    "medgemma-27b":   ("google/medgemma-27b-it",                     "vlm", 800),
    "qwen2.5vl-7b":   ("Qwen/Qwen2.5-VL-7B-Instruct",                "vlm", 800),
    # Qwen (Alibaba), thinking models
    "qwen3-8b":       ("Qwen/Qwen3-8B",                              "llm", 4000),
    "qwen3-32b":      ("Qwen/Qwen3-32B",                             "llm", 4000),
    # Llama (Meta)
    "llama3.1-8b":    ("meta-llama/Llama-3.1-8B-Instruct",           "llm", 800),
    "llama3.3-70b":   ("meta-llama/Llama-3.3-70B-Instruct",          "llm", 800),
    # Mistral
    "ministral-8b":   ("mistralai/Ministral-8B-Instruct-2410",       "llm", 800),
    "mistral-24b":    ("mistralai/Mistral-Small-24B-Instruct-2501",  "llm", 800),
    # Phi (Microsoft)
    "phi4-14b":       ("microsoft/phi-4",                            "llm", 800),
    "phi4-reasoning": ("microsoft/Phi-4-reasoning",                  "llm", 4000),
    # gpt-oss (OpenAI open weights), reasoning; needs a recent transformers (>= 4.55)
    "gpt-oss-20b":    ("openai/gpt-oss-20b",                         "llm", 4000),
    "gpt-oss-120b":   ("openai/gpt-oss-120b",                        "llm", 4000),
    # DeepSeek (reasoning distills)
    "r1-qwen-7b":     ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",    "llm", 4000),
    "r1-qwen-32b":    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",   "llm", 4000),
}

# ── FROZEN PROMPTS ───────────────────────────────────────────────────
INTRO = """A patient clicked on a 3D human body model (a standing adult avatar, about 180 cm tall, in a relaxed A-pose with the arms slightly away from the body) to show where they feel pain. The 3D engine recorded the click as numbers.
"""
DICT_RAW = """What each field means:
- bone: name of the skeleton bone under the clicked point (Unreal Engine / MetaHuman skeleton naming).
- hit_point: the clicked point on the body surface, as x y z in centimeters, in the room's coordinates. z is the height above the floor (the floor is z = 0).
- hit_normal: a unit vector pointing straight out of the skin at the clicked point (room coordinates).
- bone_start: position of the start joint of that bone (the end nearer the body's centre), x y z in centimeters.
- person_front: unit vector of the direction the person is facing (room coordinates).
- person_left: unit vector pointing toward the person's left side (room coordinates).
"""
DICT_BODY = """All numbers are given in the person's own directions: +right = toward the person's right side, +front = toward where the person is facing, +up = toward the ceiling.
What each field means:
- bone: name of the skeleton bone under the clicked point (Unreal Engine / MetaHuman skeleton naming).
- click_height: height of the clicked point above the floor, in centimeters.
- click_from_bone_start: where the clicked point is relative to the start joint of that bone (the end nearer the body's centre), as right / front / up in centimeters.
- skin_direction: a unit vector pointing straight out of the skin at the clicked point, as right / front / up.
"""
QUESTION = """
Work out where on the body the patient clicked.

Answer in exactly this format:
REASONING: <step by step: how you used the numbers to decide the body part, the side and the surface>
BODY PART: <body part and exact spot, e.g. "outer side of the knee", "front of the shoulder">
SIDE: <the person's left / right / middle>
SURFACE: <front / back / inner / outer / top, or a combination>"""
# ─────────────────────────────────────────────────────────────────────

def vec(s): return [float(x) for x in s.split()]
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def f2(v): return " ".join(f"{x:.2f}" for x in v)

def record(row, variant):
    p, n, b = vec(row["hit_point"]), vec(row["hit_normal"]), vec(row["bone_pos"])
    fwd, rgt = vec(row["actor_fwd"]), vec(row["actor_right"])
    front, left = rgt, fwd                       # MetaHuman body sits turned 90 deg inside its actor
    if variant == "RAW":
        return (DICT_RAW + "\nThe click:\n"
                f"bone: {row['bone']}\nhit_point: {f2(p)}\nhit_normal: {f2(n)}\nbone_start: {f2(b)}\n"
                f"person_front: {f2(front)}\nperson_left: {f2(left)}\n")
    right = [-x for x in left]
    d = [pi - bi for pi, bi in zip(p, b)]
    off = (dot(d, right), dot(d, front), d[2])
    sk = (dot(n, right), dot(n, front), n[2])
    return (DICT_BODY + "\nThe click:\n"
            f"bone: {row['bone']}\nclick_height: {p[2]:.1f}\n"
            f"click_from_bone_start: right {off[0]:+.1f}, front {off[1]:+.1f}, up {off[2]:+.1f}\n"
            f"skin_direction: right {sk[0]:+.2f}, front {sk[1]:+.2f}, up {sk[2]:+.2f}\n")

# ── FEW-SHOT variant: same BODY numbers + 6 solved examples (answers = the human labels of those spots, short).
# Examples cover joints (knee, ankle, hip, elbow, shoulder) and the back, front and back views.
# If the spot being asked is itself an example, that example is swapped for its twin (same spot, other side),
# so a model never sees the answer to the question it is asked (leave-one-out).
FEW = [("1", "6", "outer side of the knee"), ("7", "10", "inner ankle bone"), ("29", "25", "outer side of the hip"),
       ("34", "36", "back of the elbow"), ("17", "19", "front of the shoulder"), ("42", "43", None)]
FEW_SIDE = {"1": "left", "6": "right", "7": "left", "10": "left", "29": "left", "25": "right", "34": "right",
            "36": "left", "17": "left", "19": "right", "42": "middle", "43": "middle"}
FEW_PART = {"10": "outer ankle bone", "42": "lower back, centre", "43": "middle of the back"}
QUESTION_FEW = """
Now work out where on the body the patient clicked for the new click below. Answer in exactly this format,
with BODY PART and SIDE as short as in the examples:
REASONING: <step by step: how you used the numbers>
BODY PART: <short, like the examples>
SIDE: <the person's left / right / middle>"""

def few_block(row, by_n):
    out = ["Solved examples (other patients' clicks and where they really were):"]
    for k, (a, b, part) in enumerate(FEW, 1):
        n = b if row["n"] == a else a
        lab = FEW_PART.get(n, part)
        rec = record(by_n[n], "BODY").split("The click:\n", 1)[1]
        out.append(f"\nExample {k}:\n{rec}BODY PART: {lab}\nSIDE: {FEW_SIDE[n]}")
    return "\n".join(out) + "\n"

# ── GUIDE variant: the LLM gets the RAW Unreal numbers (no conversion by us), the official meaning of each
# field, a METHOD to follow, and 6 solved examples whose reasoning shows the method being applied.
# All arithmetic for the new click is done by the LLM itself.
DICT_GUIDE = """The 3D engine is Unreal Engine. The numbers are exactly what it recorded (room coordinates, centimeters):
- bone: Hit Result "Bone Name" = name of the bone we hit (MetaHuman skeleton: thigh = upper leg, calf = lower leg, foot, ball = front of the foot, upperarm, lowerarm = forearm, hand, clavicle = collarbone, spine_01..05 = lower to upper back, pelvis, neck, head; _l = the person's left, _r = the person's right).
- hit_point: Hit Result "Impact Point" = location in world space of the contact point on the body surface (x y z). z is the height above the floor (floor z = 0).
- hit_normal: Hit Result "Impact Normal" = unit vector pointing straight out of the skin at that point (world space).
- bone_start: "Get Socket Location" of that bone = world-space position of the bone's start joint (the end nearer the body's centre).
- person_front: unit vector of the direction the person faces (world space).
- person_left: unit vector toward the person's left side (world space).

METHOD (do this arithmetic yourself, showing the numbers):
1. offset = hit_point - bone_start (subtract x, y, z separately).
2. How far forward: f = offset . person_front (dot product). How far to the person's left: l = offset . person_left. How far up: u = offset z.
3. Which way the skin faces: nf = hit_normal . person_front, nl = hit_normal . person_left, nz = hit_normal z.
   nf near +1 = front surface, near -1 = back surface; nl positive = skin facing the person's left, negative = facing the person's right; nz near +1 = top surface.
   For a left-side bone (_l), skin facing left (nl > 0) is the OUTER side and skin facing right is the INNER side; for a right-side bone it is the opposite.
4. Use the bone, the height z and how far along the bone you are (u) to decide the part (e.g. near the start of calf = knee, far down the calf = ankle).
5. SIDE: from the bone name (_l / _r); for bones in the middle (spine, pelvis, neck, head) from the sign of l (positive = left, near 0 = middle).
"""

def guide_example(row, part, side):
    """A solved example in RAW form, with the method applied step by step (this is a demonstration only)."""
    p, n, b = vec(row["hit_point"]), vec(row["hit_normal"]), vec(row["bone_pos"])
    front, left = vec(row["actor_right"]), vec(row["actor_fwd"])
    o = [pi - bi for pi, bi in zip(p, b)]
    f, l = dot(o, front), dot(o, left); nf, nl = dot(n, front), dot(n, left)
    raw = record(row, "RAW").split("The click:\n", 1)[1]
    why = (f"REASONING: 1. offset = ({f2(p)}) - ({f2(b)}) = ({f2(o)}). "
           f"2. f = {f:+.1f} cm, l = {l:+.1f} cm, u = {o[2]:+.1f} cm. "
           f"3. nf = {nf:+.2f}, nl = {nl:+.2f}, nz = {n[2]:+.2f}. "
           f"4. bone {row['bone']} at height {p[2]:.1f} cm -> {part}.\n")
    return raw + why + f"BODY PART: {part}\nSIDE: {side}"

def rawfew_block(row, by_n):
    """RAWFEW: same 6 examples in raw numbers with ONLY the answer (no method, no worked steps)."""
    out = ["Solved examples (other patients' clicks and where they really were):"]
    for k, (a, b, part) in enumerate(FEW, 1):
        n = b if row["n"] == a else a
        raw = record(by_n[n], "RAW").split("The click:\n", 1)[1]
        out.append(f"\nExample {k}:\n{raw}BODY PART: {FEW_PART.get(n, part)}\nSIDE: {FEW_SIDE[n]}")
    return "\n".join(out) + "\n"

def guide_block(row, by_n):
    out = ["Solved examples (other patients' clicks, the method applied, and where they really were):"]
    for k, (a, b, part) in enumerate(FEW, 1):
        n = b if row["n"] == a else a
        out.append(f"\nExample {k}:\n" + guide_example(by_n[n], FEW_PART.get(n, part), FEW_SIDE[n]))
    return "\n".join(out) + "\n"

QUESTION_GUIDE = """
Now apply the METHOD to the new click below. Do the arithmetic yourself and show it. Answer in exactly this format:
REASONING: <steps 1-5 with your numbers>
BODY PART: <short, like the examples>
SIDE: <the person's left / right / middle>"""

BY_N = {}
def prompt(row, variant):
    if variant in ("FEW", "GUIDE", "RAWFEW") and not BY_N:
        BY_N.update({r["n"]: r for r in csv.DictReader(open(CLICKS_CSV, encoding="utf-8"))})
    if variant == "RAWFEW":                     # field meanings + raw examples; the LLM must find its own method
        new = record(row, "RAW").split("The click:\n", 1)[1]
        return INTRO + "\n" + DICT_GUIDE.split("\nMETHOD")[0] + "\n\n" + rawfew_block(row, BY_N) + QUESTION_FEW + "\n\nThe new click:\n" + new
    if variant == "GUIDE":
        new = record(row, "RAW").split("The click:\n", 1)[1]
        return INTRO + "\n" + DICT_GUIDE + "\n" + guide_block(row, BY_N) + QUESTION_GUIDE + "\n\nThe new click:\n" + new
    if variant == "FEW":
        if not BY_N:
            BY_N.update({r["n"]: r for r in csv.DictReader(open(CLICKS_CSV, encoding="utf-8"))})
        new = record(row, "BODY").split("The click:\n", 1)[1]
        return INTRO + "\n" + DICT_BODY + "\n" + few_block(row, BY_N) + QUESTION_FEW + "\n\nThe new click:\n" + new
    return INTRO + "\n" + record(row, variant) + QUESTION

# ── model loading / generation ───────────────────────────────────────
model = tok = None
def load(name):
    global model, tok
    import torch
    mid, kind, _ = MODELS[name]
    print(f"=== LOADING {mid} ===")
    if kind == "vlm":
        from transformers import AutoModelForImageTextToText, AutoProcessor
        tok = AutoProcessor.from_pretrained(mid)
        model = AutoModelForImageTextToText.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="auto")
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype="auto", device_map="auto")

def unload():
    global model, tok
    import gc, torch
    model = tok = None; gc.collect(); torch.cuda.empty_cache()

TEMPLATE_KW = {"qwen3.8-27b": {"reasoning_effort": "medium"}}

def generate(name, text):
    import torch
    _, kind, max_new = MODELS[name]
    if kind == "vlm":
        msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    else:
        msgs = [{"role": "user", "content": text}]
    kw = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    try:                                   # Qwen3.8 thinks at "xhigh" by default -> ask for "medium" (shorter, fewer cut-offs)
        inputs = tok.apply_chat_template(msgs, **kw, **TEMPLATE_KW.get(name, {}))
    except TypeError:
        inputs = tok.apply_chat_template(msgs, **kw)
    inputs = inputs.to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

def final_part(text):
    """Drop any thinking block and keep the last answer (reasoning models write a lot first)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in text: text = text.split("</think>")[-1]
    m = list(re.finditer(r"assistantfinal|final<\|message\|>", text))   # gpt-oss final channel
    return text[m[-1].end():] if m else text

def field(text, name):
    hits = re.findall(rf"\**\s*{name}\s*\**\s*:\s*\**\s*(.*)", final_part(text), re.I)   # also "**BODY PART**:"
    return hits[-1].strip().strip("*").strip() if hits else ""

# ── scoring (same keyword rule as all earlier location scores) ───────
W = {'knee':['knee','patell','menisc'],'shoulder':['shoulder','rotator','clavic','collarbone','acromio','scapul'],
     'spine':['back','spine','lumbar','thoracic','vertebr','sacr','spinal'],'elbow':['elbow','epicond'],
     'hand':['hand','finger','thumb','metacarp','knuckle','palm'],'neck':['neck','cervical'],
     'hip':['hip','groin','pelvi','buttock','gluteal'],'ankle':['ankle','achilles','heel','malleol'],
     'foot':['foot','toe','heel','metatars','arch'],'leg':['leg','shin','tibia','calf','thigh'],
     'head':['head','face','jaw','nose','skull','cheek','eye','orbit','forehead','facial','nasal'],
     'arm':['arm','humer','bicep','tricep'],'calf':['calf','lower leg','achilles'],'thigh':['thigh','hamstring','quad','femur'],
     'wrist':['wrist','scaphoid'],'eye':['eye','orbit'],'groin':['groin','hip','pelvi','adduct']}
def sides(l):
    s = set()
    if re.search(r"\bleft\b", l): s.add("left")
    if re.search(r"\bright\b", l): s.add("right")
    if re.search(r"bilateral|both|midline|middle", l): s.add("bilateral")
    return s

def score(cases, part_text, side_text):
    """cases: benchmark rows; part_text/side_text: dict screenshot -> text. Returns % part, side, both."""
    P = S = B = ns = 0
    for c in cases:
        bp = part_text.get(c["screenshot_file"], "").lower(); sd = side_text.get(c["screenshot_file"], "").lower()
        p_ok = any(w in bp for w in W[c["body_region"]])
        s_ok = (c["side"] in sides(sd)) if c["side"] in ("left", "right") else None
        P += p_ok; ns += s_ok is not None; S += bool(s_ok); B += p_ok and (s_ok is None or s_ok)
    n = len(cases)
    return round(100 * P / n), round(100 * S / max(ns, 1)), round(100 * B / n)

def do_score():
    cases = list(csv.DictReader(open(BENCH_CSV, encoding="utf-8-sig")))
    clicks = list(csv.DictReader(open(CLICKS_CSV, encoding="utf-8")))
    rules = {r["screenshot_file"]: r["text_3d"] for r in clicks}
    print(f"{'reader':28s} {'variant':6s} {'spots':>5s}  part  side  BOTH   (% of 100 cases)")
    print(f"{'hand-made rules (to_text.py)':28s} {'-':6s} {len(rules):5d}  " + "  ".join(f"{x:4d}" for x in score(cases, rules, rules)))
    if not os.path.exists(OUT_CSV): return
    rows = list(csv.DictReader(open(OUT_CSV, encoding="utf-8")))
    for key in sorted({(r["model"], r["variant"]) for r in rows}):
        rr = [r for r in rows if (r["model"], r["variant"]) == key]
        for r in rr:                                   # re-read answers with the current parser
            r["body_part"], r["side"] = field(r["response"], "BODY PART"), field(r["response"], "SIDE")
        bp = {r["screenshot_file"]: r["body_part"] for r in rr}; sd = {r["screenshot_file"]: r["side"] for r in rr}
        sub = [c for c in cases if c["screenshot_file"] in bp]          # pilot: only the spots run so far
        print(f"{key[0]:28s} {key[1]:6s} {len(rr):5d}  " + "  ".join(f"{x:4d}" for x in score(sub, bp, sd))
              + ("" if len(rr) == len(rules) else f"   (on {len(sub)} cases)"))

# ── main ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[], choices=list(MODELS))
    ap.add_argument("--variants", nargs="+", default=["RAW", "BODY"], choices=["RAW", "BODY", "FEW", "GUIDE", "RAWFEW"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N spots (pilot)")
    ap.add_argument("--score", action="store_true"); ap.add_argument("--list", action="store_true")
    ap.add_argument("--show", action="store_true", help="print the prompt for spot 1 and exit")
    a = ap.parse_args()
    if a.list:
        for k, (m, kind, t) in MODELS.items(): print(f"{k:16s} {m:46s} {kind}  max_tokens={t}")
        return
    clicks = list(csv.DictReader(open(CLICKS_CSV, encoding="utf-8")))
    if a.show:
        for v in a.variants: print(f"===== {v} =====\n{prompt(clicks[0], v)}\n")
        return
    if a.score or not a.models:
        do_score(); return
    if a.limit: clicks = clicks[:a.limit]
    done = set()
    if os.path.exists(OUT_CSV):
        done = {(r["model"], r["variant"], r["screenshot_file"]) for r in csv.DictReader(open(OUT_CSV, encoding="utf-8"))}
    fields = ["model", "variant", "n", "screenshot_file", "where_to_click", "bone", "body_part", "side", "surface",
              "reasoning", "response", "seconds"]
    new = not os.path.exists(OUT_CSV)
    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new: w.writeheader()
        for name in a.models:
            todo = [(r, v) for v in a.variants for r in clicks if (name, v, r["screenshot_file"]) not in done]
            print(f"{name}: {len(todo)} to run")
            if not todo: continue
            load(name)
            for i, (r, v) in enumerate(todo, 1):
                t = time.time(); out = generate(name, prompt(r, v))
                w.writerow({"model": name, "variant": v, "n": r["n"], "screenshot_file": r["screenshot_file"],
                            "where_to_click": r["where_to_click"], "bone": r["bone"],
                            "body_part": field(out, "BODY PART"), "side": field(out, "SIDE"),
                            "surface": field(out, "SURFACE"), "reasoning": field(out, "REASONING"),
                            "response": out, "seconds": round(time.time() - t, 1)})
                f.flush()
                print(f"[{name} {v} {i}/{len(todo)}] #{r['n']} {r['where_to_click'][:30]:30s} -> "
                      f"{field(out, 'SIDE')[:12]:12s} | {field(out, 'BODY PART')[:40]}")
            unload()
    do_score()

if __name__ == "__main__":
    main()
