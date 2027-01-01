"""
Conversation benchmark: the doctor LLM may ASK THE PATIENT QUESTIONS before diagnosing.
A fixed "patient AI" answers from a patient fact sheet (made once from the case report).

Steps (on the server):
  1) Make the patient fact sheets (once, about 100 calls), then check a few by hand:
       CUDA_VISIBLE_DEVICES=7 python chat_benchmark.py --make_facts
     -> patient_facts.csv  (column leak_words lists any diagnosis words found: fix those rows by hand)
  2) Run the chats, one doctor model per command, 2 GPUs (patient on the first, doctor on the second):
       CUDA_VISIBLE_DEVICES=6,7 python chat_benchmark.py --doctor phi4-14b
     -> chat_<doctor>.csv  (one row per case x condition, with the full conversation). Safe to stop and restart.

Conditions:
  VC   vague message, then chat
  LC   vague message + the location from the 3D click (the doctor model's OWN few-shot step-1 reading),
       written into the patient's first message in words, then chat
  KC   clear message (location in the patient's own words), then chat
  SCL  like LC (vague message + 3D location), but the questions are the FIXED intake checklist of the
       Unreal system (server.py: 4 history + 11 symptom fields, one fixed question each, same order for
       every patient) + a multi-motion test in place of the avatar movement test (3-4 motions chosen from
       the 3D reading, e.g. knee: bend / straighten / twist), so 18-19 questions; the doctor model only reads the answers and diagnoses (one call)
  SCLI   SCL + the screenshot of the click (red dot) shown to the doctor (vision models only)
  SCLR   SCL + 5 similar published case reports retrieved by rag.py (run python rag.py --build first)
  SCLRI  SCL + screenshot + similar cases
  SCLC   SCL + 10 candidate injuries from the big database (rag2.py: PMC-Patients + MedCPT)
  SCLCI  SCLC + screenshot
  SCLS   SCL answered --samples times (temperature 0.7), combined by rank points (self-consistency)
  SCLW   SCL with the 3D location written into the patient's own words (patient answers unchanged)
  SCLQ   combined: anatomy candidates under the click -> 3 deciding questions -> final answer (needs avatar_anatomy.json)
  SCLV   "the avatar checks the diagnosis" (avatar_verify.py; build its anatomy table first)
  SCLK   SCL + step-by-step reasoning: key symptoms -> 10 candidates (incl. rare) -> check each -> top 3
--reader NAME uses another step-1 model's 3D reading (e.g. --reader phi4-14b, the best few-shot reader).
Patient rule v2 (default, --patient_rule): when the fact sheet is silent the patient says "I don't remember",
not "no"; results go to chat_<doctor>_v2.csv. Fixed-checklist answers are cached and reused across doctors.
In VC and LC the patient cannot describe the spot more exactly than in the first message (that is the
premise of the vague message); in KC the patient can describe it. The doctor may ask up to --max_q questions.
"""
import argparse, csv, json, os, re, sys, time

# ─── EDIT THESE PATHS FOR YOUR SERVER ────────────────────────────────
BENCH_CSV  = "benchmark_100_single_turn.csv"
READER_CSV = "step1_3d_readings.csv"
FACTS_CSV  = "patient_facts.csv"
OUT_DIR    = "."
SHOT_DIR   = "screenshots_crop"        # zoomed screenshots with the red dot (same as VI)
# ─────────────────────────────────────────────────────────────────────

MODELS = {  # name: (Hugging Face id, kind, max new tokens per turn)
    "phi4-14b":     ("microsoft/phi-4", "llm", 600),
    "r1-qwen-32b":  ("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "llm", 4000),
    "gpt-oss-20b":  ("openai/gpt-oss-20b", "llm", 4000),
    "medgemma-4b":  ("google/medgemma-4b-it", "vlm", 600),
    "medgemma-4b-grpo": ("medgemma4b_grpo", "vlm", 600),   # SFT (lora_A) + GRPO, from train_grpo.py
    "medgemma-4b-bgrpo": ("medgemma4b_bgrpo", "vlm", 600), # SFT with MedCaseReasoning (lora_B2) + GRPO
    "medgemma-27b-bgrpo": ("medgemma27b_bgrpo", "vlm", 600), # 27B: SFT (lora_B2_27b) + GRPO
    "medgemma-4b-cgrpo": ("medgemma4b_cgrpo", "vlm", 600),   # v3 data (angle test + better reasoning)
    "medgemma-27b-cgrpo": ("medgemma27b_cgrpo", "vlm", 600), # v3 data, 27B
    "gemma3-4b":    ("google/gemma-3-4b-it", "vlm", 400),
    "qwen2.5vl-7b": ("Qwen/Qwen2.5-VL-7B-Instruct", "vlm", 400),
    "medgemma-27b": ("google/medgemma-27b-it", "vlm", 600),
    "gemma3-27b":   ("google/gemma-3-27b-it", "vlm", 400),
    "gemma4-31b":   ("google/gemma-4-31B-it", "vlm", 700),     # needs transformers >= 5.5
    "mistral-24b":  ("mistralai/Mistral-Small-24B-Instruct-2501", "llm", 400),
    # doctors for the 2k experiment (step 1d-b)
    "qwen3-8b":     ("Qwen/Qwen3-8B", "llm", 4000),
    "qwen3.8-27b":  ("Qwen/Qwen3.8-27B", "vlm", 8000),
    "gpt-oss-120b": ("openai/gpt-oss-120b", "llm", 4000),
}
STEP1_NAME = {"phi4-14b": "phi4-14b", "r1-qwen-32b": "r1-qwen-32b", "gpt-oss-20b": "gpt-oss-20b",
              "medgemma-4b": "medgemma-4b", "medgemma-4b-grpo": "medgemma-4b", "medgemma-4b-bgrpo": "medgemma-4b", "gemma3-4b": "gemma3-4b", "qwen2.5vl-7b": "qwen2.5vl-7b",
              "medgemma-27b": "medgemma-27b", "medgemma-27b-bgrpo": "medgemma-27b",
              "medgemma-4b-cgrpo": "medgemma-4b", "medgemma-27b-cgrpo": "medgemma-27b"}
SCL_FAMILY = {"SCL", "SCLI", "SCLR", "SCLRI", "SCLC", "SCLCI", "SCLK", "SCLS", "SCLW", "SCLV", "SCLQ", "SCLA"}
# SCLQ = combined method: candidates from the structures under the click (avatar_verify) + the doctor's own top 3 ->
#        the doctor asks 3 DECIDING questions to tell its top 5 apart -> patient answers (with a consistency check)
#        -> final top 3 from the whole conversation
# SCLV = "the avatar checks the diagnosis" (avatar_verify.py): candidates from the structures under the clicked spot
#        + the doctor's own top 3, each checked against the click, the motion answers and the story
# SCLS = SCL answered N times with sampling (self-consistency); SCLW = SCL with the 3D location written INTO the
# patient's own words ("something in my leg (the outer side of the knee, left side) snaps"), like the clear message
# fixed checklist; I = + screenshot, R = + 5 similar cases (rag.py), C = + 10 candidate injuries (rag2.py, big database)

# ── FROZEN PROMPTS ───────────────────────────────────────────────────
FACTS_PROMPT = """Below is a published medical case report about a sports injury.
Write a PATIENT FACT SHEET: only what the patient himself or herself would know and could tell a doctor.

Include: age, sex, sport and level, how and when it started, what the patient feels (pain, snapping, swelling,
weakness, numbness...), what makes it better or worse, what the patient can or cannot do, earlier injuries or
illnesses, treatments already tried and whether they helped, and exactly where it hurts in everyday words.
Do NOT include: the diagnosis or any disease name, results of examinations, X-rays, scans or blood tests,
what doctors found or said, surgery or treatment given AFTER the visit described here.
Write short bullet points in plain everyday language (no medical terms).

Case report:
{case}

PATIENT FACT SHEET:"""

PATIENT_PROMPT = """You are role-playing a patient chatting with a doctor. Stay in character.
Your facts:
{facts}

Rules:
- Answer ONLY the doctor's latest question, in 1 or 2 short sentences, in plain everyday words.
{unknown_rule}
- Never name a disease or diagnosis, and never mention scans, X-rays or test results.
{where_rule}
Conversation so far:
{history}
Doctor: {question}
Patient:"""

WHERE_VAGUE = ("- You cannot describe exactly where it hurts. If asked where, say it is hard to describe and repeat only "
               "what you said in your first message. Do not use words such as knee, ankle, shoulder, elbow, hip, wrist "
               "unless they were in your first message.\n")
UNKNOWN_OLD = '- Use only your facts. If your facts do not say, answer "I\'m not sure" or "not that I noticed".'
# v2 (default): silence in the facts must not become a "no" (v1 did that and misled the doctor)
UNKNOWN_NEW = ('- Use only your facts. If your facts do not say, answer "I don\'t remember" or "I\'m not sure". '
               'Say "no" ONLY if your facts clearly say it did not happen.')
WHERE_FREE = "- If asked where it hurts, describe the spot in everyday words.\n"

DOCTOR_PROMPT = """You are a sports medicine physician chatting with a patient online. You cannot examine the patient or order tests during this chat.
You may ask up to {max_q} short questions, ONE question per reply, to find the diagnosis.

Each reply must be EITHER exactly one line:
QUESTION: <one short question for the patient>
OR, when you are ready, the final answer in exactly this format:
REASONING: <two to four sentences: which facts point to your diagnosis and location>
DIAGNOSIS 1: <most likely diagnosis>
DIAGNOSIS 2: <second most likely>
DIAGNOSIS 3: <third most likely>
LOCATION: <side (left/right/both/midline)> <body part>
NEXT STEP: <one sentence: imaging, referral, or home care>

Patient's first message: {message}"""

# Fixed intake checklist of the Unreal system (server.py PATIENT_HISTORY_FIELDS + PATIENT_SYMPTOM_FIELDS, minus
# "region", which comes from the click), one plain question per field, plus the multi-motion questions (MOTIONS).
CHECKLIST = [
    ("age", "How old are you?"),
    ("gender", "Are you male or female?"),
    ("activity_level", "How active are you: which sport, and at what level?"),
    ("previous_injury", "Have you ever injured this same area before?"),
    ("location", "Where exactly does it hurt?"),
    ("pain_severity", "On a scale from 0 to 10, how bad is the pain?"),
    ("pain_type", "What does the pain feel like: sharp, dull, throbbing or aching?"),
    ("duration", "How long ago did it start?"),
    ("onset_type", "Did it start suddenly at one moment, or build up gradually?"),
    ("mechanism", "What were you doing when it started?"),
    ("swelling", "Is there any swelling?"),
    ("bruising", "Is there any bruising?"),
    ("mobility_limitation", "How does it affect your movement? Can you walk or use it normally?"),
    ("instability", "Does it ever feel unstable, or like it gives way?"),
    ("popping_sensation", "Did you feel or hear a pop or a snap?"),
]

# Multi-motion test, a stand-in for the system's avatar movement test: several motions for the clicked body
# part, one question each (pain 0-10). Chosen from the 3D READING (not the true answer); case reports have no
# pain-at-angle data, so angles are not asked.
MOTIONS = [  # (words in the 3D reading, motions)
    (r"knee|patell",                       ["bend your knee", "straighten your knee fully", "twist on that leg with the foot planted"]),
    (r"ankle|heel|achilles|malleol",       ["point your toes up", "point your toes down", "turn your foot inward", "turn your foot outward"]),
    (r"foot|toe|arch|metatars",            ["stand on your toes", "bend your toes", "walk or put full weight on that foot"]),
    (r"shin|calf|lower leg|tibia",         ["stand on your toes", "point your toes up", "walk or run"]),
    (r"hip|groin|buttock|thigh|hamstring", ["lift your leg forward", "move your leg out to the side", "turn your leg inward and outward", "bend forward to touch your toes"]),
    (r"shoulder|collarbone|clavic|scapul", ["raise your arm forward over your head", "raise your arm out to the side", "reach behind your back"]),
    (r"elbow",                             ["bend your elbow", "straighten your elbow fully", "turn your palm up and down"]),
    (r"wrist|forearm",                     ["bend your wrist up and down", "turn your palm up and down", "grip something tightly"]),
    (r"hand|finger|thumb|knuckle|palm",    ["make a fist", "straighten your fingers fully", "pinch or grip something"]),
    (r"upper arm|bicep|tricep|humer|arm",  ["bend your elbow", "raise your arm over your head", "lift something heavy"]),
    (r"neck|cervical",                     ["turn your head to each side", "tilt your head toward each shoulder", "look up and look down"]),
    (r"head|face|jaw|eye|nose|cheek|chin", ["open your mouth wide or chew", "move your eyes in all directions", "press gently on the spot"]),
    (r"back|spine|lumbar|thoracic",        ["bend forward", "bend backward", "twist your upper body to each side"]),
]
GENERIC_MOTIONS = ["bend it", "straighten it", "twist or turn it"]

def motion_questions(body_part):
    bp = (body_part or "").lower()
    motions = next((m for pat, m in MOTIONS if re.search(pat, bp)), GENERIC_MOTIONS)
    return [("motion", f"Does it hurt when you {m}? If yes, how much from 0 to 10?") for m in motions]

# SCLA: the avatar's graded MOVEMENT TEST from the Unreal system (server.py MOVABLE_BONES: one movement of the clicked
# body part at 5 fixed angles, pain 0-10 at each step), chosen from the 3D READING (never the true answer).
# Order matters: the first matching pattern wins ("back of the knee" -> knee, "lower back" -> back).
ANGLE_TESTS = [  # (words in the 3D reading, movement shown by the avatar, angles in degrees)   [server.py bone]
    (r"knee|patell|shin|calf|lower leg|tibia|fibula",          "bend your knee",                  [20, 35, 50, 65, 80]),  # calf
    (r"ankle|heel|achilles|malleol|foot|toe|arch|metatars",    "turn your foot inward",           [5, 12, 18, 24, 30]),   # foot
    (r"hip|groin|buttock|thigh|hamstring|pelvi",               "raise your leg forward",          [10, 20, 30, 40, 45]),  # thigh
    (r"elbow|forearm",                                         "bend your elbow",                 [20, 35, 50, 65, 80]),  # lowerarm
    (r"shoulder|collarbone|clavic|scapul|upper arm|bicep|tricep|humer|armpit", "raise your arm",  [20, 35, 50, 65, 80]),  # upperarm
    (r"wrist|hand|finger|thumb|knuckle|palm",                  "bend your wrist and hand",        [10, 18, 25, 33, 40]),  # hand
    (r"neck|cervical",                                         "turn your head",                  [15, 20, 30, 40]),      # neck_02 (server lists 30 twice)
    (r"back|spine|lumbar|thoracic",                            "bend your back (minus = backward, plus = forward)", [-20, -10, 0, 20, 40]),  # spine_05
]
ANGLE_RULE = ('- For this movement test, estimate your pain at each step from what you know about your pain (where it '
              'is, how bad it is, which movements make it worse or better). If your facts give you no idea about this '
              'movement, answer "I don\'t know".')

def angle_question(body_part):
    bp = (body_part or "").lower()
    t = next(((m, a) for pat, m, a in ANGLE_TESTS if re.search(pat, bp)), None)
    if not t: return None
    m, angles = t
    return (f"Movement test on the 3D body model: the avatar will {m} step by step to "
            + ", ".join(f"{x} degrees" for x in angles)
            + ". For each step, rate your pain from 0 to 10, like this: "
            + ", ".join(f"{x} degrees: ?" for x in angles) + ".")
CHECKLIST_DOCTOR = """You are a sports medicine physician. A patient sent a message and then answered a fixed set of intake questions.
You cannot examine the patient or order tests.

Patient's first message: {message}

Intake questions and answers:
{qa}
{extra}
Based on this information alone, answer in exactly this format:
REASONING: <two to four sentences: which facts point to your diagnosis and location>
DIAGNOSIS 1: <most likely diagnosis>
DIAGNOSIS 2: <second most likely>
DIAGNOSIS 3: <third most likely>
LOCATION: <side (left/right/both/midline)> <body part>
NEXT STEP: <one sentence: imaging, referral, or home care>"""

IMAGE_TEXT = ("\nThe image is a screenshot of the 3D body model the patient clicked on; the red dot (green ring) marks "
              "the spot where it hurts.\n")
# SCLK: step-by-step reasoning over the same intake (no training): key symptoms -> 10 candidates -> check each -> top 3
KEY_PROMPT = """A patient sent a message and answered intake questions.

Patient's first message: {message}

Intake questions and answers:
{qa}

Write the KEY FINDINGS: the facts that help find the diagnosis (age, sport, where it is, how it started, what it feels
like, what makes it worse, what the patient cannot do, earlier injuries or treatment). Keep clear "no" answers that
matter. Leave out answers such as "I don't remember" or "I'm not sure". Short bullet points, at most 10, nothing else."""

CANDS_PROMPT = """You are a sports medicine physician.
Key findings for a patient:
{key}

List 10 possible diagnoses for this patient, from most to least likely. Include uncommon and rare injuries that fit the
location and the story, not only the common ones. Each must name a specific condition and structure.
Answer with exactly 10 numbered lines (1. ... 10.), nothing else."""

CHECK_PROMPT = """You are a sports medicine physician.
Key findings for a patient:
{key}

Candidate diagnoses:
{cands}

Check each candidate against the key findings. For each, write one line:
<number>. <candidate> | FITS: <findings that support it> | AGAINST: <findings that do not fit> | SCORE: <0-10>
A finding that is typical and specific for a candidate (for example a snapping sensation at one exact spot) counts much
more than a general finding (pain, swelling). Answer with the 10 lines only."""

FINAL_PROMPT = """You are a sports medicine physician. You cannot examine the patient or order tests.
Key findings:
{key}

Candidates checked against the findings:
{check}

Choose the three best-supported diagnoses and answer in exactly this format:
REASONING: <two to four sentences: which findings point to your diagnosis and location>
DIAGNOSIS 1: <most likely diagnosis>
DIAGNOSIS 2: <second most likely>
DIAGNOSIS 3: <third most likely>
LOCATION: <side (left/right/both/midline)> <body part>
NEXT STEP: <one sentence: imaging, referral, or home care>"""

DECIDE_PROMPT = """You are a sports medicine physician. A patient sent a message and answered intake questions.
You cannot examine the patient or order tests.

Patient's first message: {message}

Intake questions and answers:
{qa}

Possible diagnoses for this spot (from your own first impression and from the structures under the clicked spot):
{cands}

1. Choose the 5 most likely diagnoses for this patient.
2. Ask the patient 3 short questions in everyday words that would best TELL THESE 5 APART: ask about specific symptoms,
   triggers, movements, sensations (snapping, locking, giving way, a pop, numbness) or history that differ between them.
   Do not repeat questions already asked.
Answer in exactly this format:
TOP 5: <diagnosis>; <diagnosis>; <diagnosis>; <diagnosis>; <diagnosis>
QUESTION 1: <question>
QUESTION 2: <question>
QUESTION 3: <question>"""

TOP5_TEXT = ("\nDiagnoses you were considering (a list to consider, NOT the answer): {top5}\n")

CONSIST_PROMPT = """Fact sheet of a role-played patient:
{facts}

Question: {question}
Patient's answer: {answer}

Does the answer state anything that is NOT in the fact sheet or that contradicts it? ("I don't remember" / "I'm not sure"
is always fine.) Reply with exactly one word: CONSISTENT or INCONSISTENT."""

CAND_TEXT = ("\nInjuries seen in similar published cases (a list to consider, NOT the answer; use one only if it fits "
             "this patient's story and location):\n{cands}\n")
RAG_TEXT = ("\nSimilar published case reports (for reference only; this patient may have a different injury):\n"
            "{cases}\n")

LIMB_RE = re.compile(r"\b(my|his|her|the) (leg|legs|arm|arms|foot|feet|hand|hands|back|neck|head|face|hip|chest|mouth|jaw|"
                     r"knee|thigh|shoulder|ankle|wrist|elbow|finger|toe|eye|nose)\b", re.I)

def location_in_words(vague, bp, side):
    """Put the 3D location into the patient's own sentence, right after the first body word."""
    if not bp: return vague
    loc = f" ({bp.rstrip('.')}" + (f", {side} side)" if side in ("left", "right") else ")")
    m = LIMB_RE.search(vague)
    return vague[:m.end()] + loc + vague[m.end():] if m else vague + f" It is at the {bp.rstrip('.')}."

LOCATION_SENTENCE = " I also clicked the spot on the 3D body model: it is the {bp}, {side} side."
FORCE_FINAL = ("\n\n(The doctor has used all {max_q} questions. Now give the final answer in the exact format: "
               "REASONING, DIAGNOSIS 1, DIAGNOSIS 2, DIAGNOSIS 3, LOCATION, NEXT STEP.)")
# ─────────────────────────────────────────────────────────────────────

def final_part(t):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    if "</think>" in t: t = t.split("</think>")[-1]
    m = list(re.finditer(r"assistantfinal|final<\|message\|>", t))
    return (t[m[-1].end():] if m else t).strip()

def finished(name, t):
    if "gpt-oss" in name: return bool(re.search(r"assistantfinal|final<\|message\|>", t))
    if name.startswith("r1-") or name.startswith("qwen3"): return "</think>" in t
    return True

def field(t, name):
    h = re.findall(rf"\**\s*{name}\s*\**\s*:\s*\**\s*(.*)", final_part(t), re.I)
    return h[-1].strip().strip("*").strip() if h else ""

class LM:
    def __init__(self, name, gpu):
        import torch
        self.name = name
        mid, self.kind, self.max_new = MODELS[name]
        print(f"=== LOADING {mid} on cuda:{gpu} ===")
        if self.kind == "vlm":
            from transformers import AutoModelForImageTextToText, AutoProcessor
            self.tok = AutoProcessor.from_pretrained(mid)
            self.model = AutoModelForImageTextToText.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map={"": gpu})
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(mid)
            self.model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype="auto", device_map={"": gpu})

    def chat(self, msgs, max_new=None, image=None, temperature=0.0):
        import torch
        if self.kind == "vlm":
            msgs = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in msgs]
            if image is not None:
                msgs[0]["content"].insert(0, {"type": "image", "image": image})
        elif image is not None:
            sys.exit(f"{self.name} is text-only; it cannot take the screenshot")
        inputs = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                              return_dict=True, return_tensors="pt")
        inputs = inputs.to(self.model.device, dtype=torch.bfloat16) if self.kind == "vlm" else inputs.to(self.model.device)
        with torch.no_grad():
            kw = dict(do_sample=True, temperature=temperature, top_p=0.95) if temperature > 0 else dict(do_sample=False)
            out = self.model.generate(**inputs, max_new_tokens=max_new or self.max_new, **kw)
        return self.tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

ABBR = {"it": "iliotibial", "itb": "iliotibial band", "acl": "anterior cruciate ligament",
        "pcl": "posterior cruciate ligament", "mcl": "medial collateral ligament", "lcl": "lateral collateral ligament",
        "ucl": "ulnar collateral ligament", "fhl": "flexor hallucis longus", "epl": "extensor pollicis longus",
        "fds": "flexor digitorum superficialis", "fdp": "flexor digitorum profundus", "fpl": "flexor pollicis longus",
        "ecu": "extensor carpi ulnaris", "ecrb": "extensor carpi radialis brevis", "tfcc": "triangular fibrocartilage complex",
        "ac": "acromioclavicular", "sc": "sternoclavicular", "mtp": "metatarsophalangeal", "pip": "proximal interphalangeal",
        "dip": "distal interphalangeal", "cmc": "carpometacarpal", "oa": "osteoarthritis", "tmj": "temporomandibular joint",
        "asis": "anterior superior iliac spine", "aiis": "anterior inferior iliac spine", "ocd": "osteochondritis dissecans",
        "mpfl": "medial patellofemoral ligament", "cecs": "chronic exertional compartment syndrome"}
DX_STOP = set("of the a an with and or in at on to left right possible likely probable".split())

def _norm_dx(x):
    x = re.sub(r"\(.*?\)", " ", x.lower())
    words = re.sub(r"[^a-z0-9]", " ", x).split()
    words = " ".join(ABBR.get(w, w) for w in words).split()
    return " ".join(w for w in words if w not in DX_STOP)

def _same(a, b):
    """Two normalised diagnosis names count as the same if their word sets overlap >= 75%."""
    A, B = set(a.split()), set(b.split())
    return bool(A and B) and len(A & B) / len(A | B) >= 0.75

def combine_answers(answers):
    """Rank points: DIAGNOSIS 1 = 3, 2 = 2, 3 = 1, summed over answers; names that are the same after expanding
    abbreviations (IT band = iliotibial band, ACL = anterior cruciate ligament ...) and >= 75% word overlap count as
    one diagnosis; ties -> the one seen first. Returns an answer in the usual format."""
    from collections import Counter
    pts, first, shown = Counter(), {}, {}
    for a in answers:
        for i in (1, 2, 3):
            d = field(a, f"DIAGNOSIS {i}")
            k = _norm_dx(d)
            if not k: continue
            k = next((old for old in pts if _same(old, k)), k)     # merge synonyms / abbreviations
            pts[k] += 4 - i; first.setdefault(k, len(first)); shown.setdefault(k, d)
    top = sorted(pts, key=lambda k: (-pts[k], first[k]))[:3]
    loc = next((field(a, "LOCATION") for a in answers if field(a, "LOCATION")), "")
    return "\n".join([f"REASONING: combined from {len(answers)} answers by rank points"] +
                      [f"DIAGNOSIS {i}: {shown[k]}" for i, k in enumerate(top, 1)] + [f"LOCATION: {loc}"])

def leak_words(text, diagnosis):
    stop = set("with without from left right acute chronic partial complete after the and of in at".split())
    words = {w for w in re.findall(r"[a-z]+", diagnosis.lower()) if len(w) > 4 and w not in stop}
    return sorted(w for w in words if w in text.lower())

def make_facts(args):
    rows = list(csv.DictReader(open(BENCH_CSV, encoding="utf-8-sig")))
    done = set()
    if os.path.exists(FACTS_CSV):
        done = {r["case_id"] for r in csv.DictReader(open(FACTS_CSV, encoding="utf-8"))}
    todo = [r for r in rows if r["case_id"] not in done][:args.limit]
    print(f"{len(done)} fact sheets done, {len(todo)} to make")
    if not todo: return
    lm = LM(args.patient, 0)
    new = not os.path.exists(FACTS_CSV)
    with open(FACTS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "hidden_diagnosis", "facts", "leak_words"])
        if new: w.writeheader()
        for i, r in enumerate(todo, 1):
            facts = final_part(lm.chat([{"role": "user", "content": FACTS_PROMPT.format(case=r["source_case_text"][:12000])}], 700))
            lw = leak_words(facts, r["hidden_diagnosis"])
            w.writerow({"case_id": r["case_id"], "hidden_diagnosis": r["hidden_diagnosis"], "facts": facts,
                        "leak_words": " ".join(lw)})
            f.flush()
            print(f"[{i}/{len(todo)}] {r['case_id']} leak: {lw or '-'}")
    print("Saved:", FACTS_CSV, "-> open it and check rows with leak_words (and a few others) by hand")

def own_reading(doctor, reader=None, variant="FEW"):
    """3D reading per screenshot: the doctor's own few-shot reading, or another model's (--reader)."""
    csv.field_size_limit(10**9)
    name = reader or STEP1_NAME[doctor]
    out = {}
    for r in csv.DictReader(open(READER_CSV, encoding="utf-8")):
        if r["model"] == name and r["variant"] == variant:
            ok = finished(name, r["response"])
            out[r["screenshot_file"]] = (field(r["response"], "BODY PART"), field(r["response"], "SIDE")) if ok else ("", "")
    if len(out) < 60: sys.exit(f"Need the 60 {variant} readings of {name} in {READER_CSV}")
    return out

def run_chat(args):
    rows = list(csv.DictReader(open(BENCH_CSV, encoding="utf-8-sig")))
    if args.limit: rows = rows[:args.limit]
    facts = {r["case_id"]: r["facts"] for r in csv.DictReader(open(FACTS_CSV, encoding="utf-8"))}
    missing = [r["case_id"] for r in rows if r["case_id"] not in facts]
    if missing: sys.exit(f"No fact sheet for {missing[:5]}: run --make_facts first")
    reading = own_reading(args.doctor, args.reader, args.reader_variant) if ({"LC"} | SCL_FAMILY) & set(args.conditions) else {}
    unknown_rule = UNKNOWN_NEW if args.patient_rule == "v2" else UNKNOWN_OLD
    out_csv = os.path.join(OUT_DIR, f"chat_{args.doctor}" + ("_v2" if args.patient_rule == "v2" else "")
                           + (f"_reader-{args.reader}" if args.reader else "") + ("_ft" if args.adapter else "") + ".csv")
    # fixed-checklist answers do not depend on the doctor -> ask each (case, question) once, reuse everywhere
    cache_path = os.path.join(OUT_DIR, f"patient_cache_{args.patient}_{args.patient_rule}.json")
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    if {"SCLR", "SCLRI"} & set(args.conditions):
        import rag
    if {"SCLC", "SCLCI"} & set(args.conditions):
        import rag2
    if {"SCLV", "SCLQ"} & set(args.conditions):
        import avatar_verify as av
        if not os.path.exists(av.KB_JSON): sys.exit(f"Build the anatomy table first: python avatar_verify.py --build")
        kb = json.load(open(av.KB_JSON, encoding="utf-8"))
    done = set()
    if os.path.exists(out_csv):
        done = {(r["case_id"], r["condition"]) for r in csv.DictReader(open(out_csv, encoding="utf-8"))}
    todo = [(r, c) for r in rows for c in args.conditions if (r["case_id"], c) not in done]
    print(f"{len(done)} done, {len(todo)} to run -> {out_csv}")
    if not todo: return
    patient, doctor = LM(args.patient, 0), LM(args.doctor, 1)
    if args.adapter:   # fine-tuned doctor (LoRA from train_lora.py)
        from peft import PeftModel
        doctor.model = PeftModel.from_pretrained(doctor.model, args.adapter).eval()
        print("=== fine-tuned adapter loaded:", args.adapter, "===")
    fields = ["doctor", "patient", "patient_rule", "case_id", "condition", "hidden_diagnosis", "body_region", "side",
              "opening_message", "n_questions", "conversation", "retrieved", "response", "patient_leak", "seconds"]
    new = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new: w.writeheader()
        for i, (r, cond) in enumerate(todo, 1):
            t0 = time.time()
            msg = r["query_clear_location"] if cond == "KC" else r["query_vague_location"]
            bp = ""
            if cond == "LC" or cond in SCL_FAMILY:
                bp, sd = reading[r["screenshot_file"]]
                if bp:   # a failed reading means no location sentence, as in a real system
                    msg = msg + LOCATION_SENTENCE.format(bp=bp.rstrip("."), side=sd.rstrip(".").lower())
            history, conv, n_q, leaks, final, retrieved = f"Patient: {msg}", [], 0, set(), "", ""
            def ask_patient(q, use_cache=False, rule=None):
                key = f"{r['case_id']}|{msg}|{q}"
                if use_cache and key in cache:
                    a = cache[key]
                else:
                    a = final_part(patient.chat([{"role": "user", "content": PATIENT_PROMPT.format(
                        facts=facts[r["case_id"]], where_rule=WHERE_FREE if cond == "KC" else WHERE_VAGUE,
                        unknown_rule=rule or unknown_rule, history=history, question=q)}]))
                    a = re.split(r"\bDoctor:", a)[0].strip()
                    if use_cache:
                        cache[key] = a
                        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)
                leaks.update(leak_words(a, r["hidden_diagnosis"]))
                return a
            if cond in SCL_FAMILY:   # fixed checklist: questions do not depend on the doctor model
                qa = []
                questions = CHECKLIST + motion_questions(bp)
                if cond == "SCLA" and angle_question(bp):
                    questions = questions + [("angles", angle_question(bp))]
                for kind, q in questions:
                    ans = ask_patient(q, use_cache=True, rule=ANGLE_RULE if kind == "angles" else None)
                    conv += [{"doctor": q}, {"patient": ans}]
                    history += f"\nDoctor: {q}\nPatient: {ans}"
                    qa.append(f"Q: {q}\nA: {ans}")
                n_q = len(questions)
                extra, image = "", None
                doc_msg = msg            # what the doctor reads as the first message
                if cond == "SCLW":       # same patient answers (cached), but the location inside the patient's words
                    doc_msg = location_in_words(r["query_vague_location"], bp, sd.rstrip(".").lower() if bp else "")
                if cond in ("SCLI", "SCLRI", "SCLCI"):
                    from PIL import Image
                    image = Image.open(os.path.join(SHOT_DIR, r["screenshot_file"])).convert("RGB")
                    extra += IMAGE_TEXT
                if cond in ("SCLR", "SCLRI"):
                    found = rag.retrieve(msg + "\n" + "\n".join(qa), bp, k=args.k)
                    extra += RAG_TEXT.format(cases=rag.format_cases(found))
                    retrieved = json.dumps([{"uid": c["uid"], "diagnosis": c["diagnosis"], "region": c["region"],
                                             "score": c["score"]} for c in found], ensure_ascii=False)
                if cond == "SCLK":     # key symptoms -> 10 candidates -> check each -> top 3 (4 doctor calls)
                    ask = lambda p, n=600: (lambda raw: final_part(raw) if finished(args.doctor, raw) else "")(
                        doctor.chat([{"role": "user", "content": p}], n))
                    key = ask(KEY_PROMPT.format(message=msg, qa="\n".join(qa)), 400)
                    cands = ask(CANDS_PROMPT.format(key=key), 400)
                    check = ask(CHECK_PROMPT.format(key=key, cands=cands), 900)
                    final = ask(FINAL_PROMPT.format(key=key, check=check), 600)
                    retrieved = json.dumps({"key_findings": key, "candidates": cands, "check": check}, ensure_ascii=False)
                    conv.append({"doctor": final})
                if cond in ("SCLC", "SCLCI"):
                    # search text: 3D location first (MedCPT reads the first 128 tokens), then message + answers
                    found = rag2.candidates(f"{bp}. {msg} " + " ".join(a for a in qa), bp, n=args.n_cand)
                    extra += CAND_TEXT.format(cands="\n".join(f"{i}. {c['title']}" for i, c in enumerate(found, 1)))
                    retrieved = json.dumps(found, ensure_ascii=False)
                if cond == "SCLQ":       # combined: anatomy candidates -> deciding questions -> final answer
                    ask = lambda p, n=600: (lambda raw: final_part(raw) if finished(args.doctor, raw) else "")(
                        doctor.chat([{"role": "user", "content": p}], n))
                    own = ask(CHECKLIST_DOCTOR.format(message=msg, qa="\n".join(qa), extra=""))
                    own3 = [field(own, f"DIAGNOSIS {i}") for i in (1, 2, 3) if field(own, f"DIAGNOSIS {i}")]
                    st = ask(av.SPOT_PROMPT.format(reading=(bp + (f", {sd}" if bp else "")) or "unknown", spots=av.SPOT_LIST), 10)
                    m = re.search(r"\d+", st or "")
                    spot_i = min(max(int(m.group(0)) - 1, 0), len(av.SPOTS) - 1) if m else None
                    cands = av.candidates_for(spot_i, kb, own3) if spot_i is not None else own3
                    plan = ask(DECIDE_PROMPT.format(message=msg, qa="\n".join(qa),
                                                    cands="\n".join(f"- {x}" for x in cands)), 500)
                    top5 = field(plan, "TOP 5")
                    asked = []
                    for k in (1, 2, 3):
                        q = field(plan, f"QUESTION {k}")
                        if not q: continue
                        ans = ask_patient(q, use_cache=True)
                        ok = final_part(patient.chat([{"role": "user", "content": CONSIST_PROMPT.format(
                            facts=facts[r["case_id"]], question=q, answer=ans)}], 10))
                        regenerated = False
                        if "INCONSISTENT" in ok.upper():       # one retry, stricter (patient-agent consistency loop)
                            ans = re.split(r"\bDoctor:", final_part(patient.chat([{"role": "user", "content": PATIENT_PROMPT.format(
                                facts=facts[r["case_id"]], where_rule=WHERE_VAGUE,
                                unknown_rule=unknown_rule + "\n- Your last answer added facts that are not in your facts. "
                                "Use ONLY your facts; if they do not say, answer \"I don't remember\".",
                                history=history, question=q)}])))[0].strip()
                            regenerated = True
                        conv += [{"doctor": q}, {"patient": ans}]
                        history += f"\nDoctor: {q}\nPatient: {ans}"
                        qa.append(f"Q: {q}\nA: {ans}"); asked.append({"q": q, "a": ans, "regenerated": regenerated})
                    n_q = len(questions) + len(asked)
                    final = ask(CHECKLIST_DOCTOR.format(message=msg, qa="\n".join(qa),
                                                        extra=TOP5_TEXT.format(top5=top5) if top5 else ""))
                    retrieved = json.dumps({"own_answer": own, "candidates": cands, "plan": plan, "asked": asked},
                                           ensure_ascii=False)
                    conv.append({"doctor": final})
                elif cond == "SCLV":       # own answer first, then the avatar check
                    ask = lambda p, n=600: (lambda raw: final_part(raw) if finished(args.doctor, raw) else "")(
                        doctor.chat([{"role": "user", "content": p}], n))
                    own = ask(CHECKLIST_DOCTOR.format(message=msg, qa="\n".join(qa), extra=""))
                    own3 = [field(own, f"DIAGNOSIS {i}") for i in (1, 2, 3) if field(own, f"DIAGNOSIS {i}")]
                    pairs = [(conv[k]["doctor"], conv[k + 1]["patient"]) for k in range(0, len(conv) - 1, 2)
                             if "doctor" in conv[k] and "patient" in conv[k + 1]]
                    reading_txt = (bp + (f", {sd}" if bp else "")) if bp else ""
                    final, det = av.verify(doctor, ask, msg, pairs, reading_txt, own3, kb)
                    retrieved = json.dumps({"own_answer": own, **det}, ensure_ascii=False)
                    conv.append({"doctor": final})
                elif cond == "SCLS":       # self-consistency: N sampled answers, combined by rank points
                    outs = []
                    for _ in range(args.samples):
                        raw = doctor.chat([{"role": "user", "content": CHECKLIST_DOCTOR.format(
                            message=msg, qa="\n".join(qa), extra=extra)}], temperature=0.7)
                        outs.append(final_part(raw) if finished(args.doctor, raw) else "")
                    retrieved = json.dumps({"samples": outs}, ensure_ascii=False)
                    final = combine_answers(outs)
                    conv.append({"doctor": final})
                elif cond not in ("SCLK", "SCLV", "SCLQ"):
                    raw = doctor.chat([{"role": "user", "content": CHECKLIST_DOCTOR.format(
                        message=doc_msg, qa="\n".join(qa), extra=extra)}], image=image)
                    final = final_part(raw) if finished(args.doctor, raw) else ""
                    conv.append({"doctor": final})
            msgs = [{"role": "user", "content": DOCTOR_PROMPT.format(max_q=args.max_q, message=msg)}]
            while cond not in SCL_FAMILY:
                raw = doctor.chat(msgs)
                reply = final_part(raw) if finished(args.doctor, raw) else ""
                q = field(reply, "QUESTION") if not re.search(r"DIAGNOSIS 1", reply, re.I) else ""
                conv.append({"doctor": reply})
                if not q or n_q >= args.max_q:
                    final = reply; break
                n_q += 1
                ans = ask_patient(q)
                conv.append({"patient": ans})
                history += f"\nDoctor: {q}\nPatient: {ans}"
                msgs += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": ans + (FORCE_FINAL.format(max_q=args.max_q) if n_q >= args.max_q else "")}]
            w.writerow({"doctor": args.doctor, "patient": args.patient, "patient_rule": args.patient_rule,
                        "retrieved": retrieved, "case_id": r["case_id"], "condition": cond,
                        "hidden_diagnosis": r["hidden_diagnosis"], "body_region": r["body_region"], "side": r["side"],
                        "opening_message": msg, "n_questions": n_q, "conversation": json.dumps(conv, ensure_ascii=False),
                        "response": final, "patient_leak": " ".join(sorted(leaks)), "seconds": round(time.time() - t0, 1)})
            f.flush()
            print(f"[{i}/{len(todo)}] {r['case_id']} {cond} q={n_q} {field(final, 'DIAGNOSIS 1')[:60]}")
    print("Saved:", out_csv)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make_facts", action="store_true")
    ap.add_argument("--doctor", choices=list(STEP1_NAME))
    ap.add_argument("--patient", default="mistral-24b", choices=list(MODELS))
    ap.add_argument("--conditions", nargs="+", default=["VC", "LC", "KC", "SCL"],
                    choices=["VC", "LC", "KC", "SCL", "SCLI", "SCLR", "SCLRI", "SCLC", "SCLCI", "SCLK", "SCLS", "SCLW", "SCLV", "SCLQ", "SCLA"])
    ap.add_argument("--samples", type=int, default=5, help="SCLS: number of sampled answers")
    ap.add_argument("--reader", default=None, help="use this step-1 model's 3D reading instead of the doctor's own")
    ap.add_argument("--reader_variant", default="FEW", choices=["FEW", "BODY", "RAW"])
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder from train_lora.py (fine-tuned doctor)")
    ap.add_argument("--n_cand", type=int, default=10, help="number of candidate injuries for SCLC / SCLCI")
    ap.add_argument("--patient_rule", default="v2", choices=["v1", "v2"],
                    help="v2 (default): 'I don't remember' when the facts are silent; v1 = the first chat run")
    ap.add_argument("--k", type=int, default=5, help="number of similar cases for SCLR / SCLRI")
    ap.add_argument("--max_q", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.make_facts: make_facts(a)
    elif a.doctor: run_chat(a)
    else: ap.print_help()

if __name__ == "__main__":
    main()
