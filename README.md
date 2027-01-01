# SPRAIN: a 3D avatar-grounded benchmark for multi-turn LLM diagnosis of sports injuries

**SPRAIN** (Sports-injury Patient Reasoning with Avatar INteraction) is a benchmark of **1,925 published sports-injury
case reports**. Each case is linked to a click on a **3D MetaHuman avatar** that marks where it hurts, and turned into a
**multi-turn patient dialogue** in which a simulated patient describes the injury in everyday language while the
click supplies the location.

Paper: *SPRAIN: A 3D Avatar-Grounded Benchmark for Multi-turn LLM Diagnosis of Sports Injuries.*
WSDM 2027 (Short Paper), Hong Kong.

| | |
|---|---|
| Cases | 1,925 (PubMed 1,499 · PMC-Patients 425 · Open-Patients 1) |
| Body side | 1,139 stated in the report · 636 assigned at random (kept consistent) · 150 midline |
| 3D avatar | 130 recorded clicks covering 70 spots on the left and right side |
| Dialogue | opening message + 3D click turn + 15 fixed intake questions + movement questions (19–20 doctor turns) |
| Labels | diagnosis, body region, spot, side, sport, age, sex, onset, treatment, rarity (common / medium / rare) |
| Baselines | 5 frozen LLM doctors with and without the 3D click, scored by 3 LLM judges |

---

## Repository layout

```
data/
  sprain.jsonl            the benchmark: one JSON record per case (all fields, dialogue included)
  sprain_cases.csv        the same cases as a flat table (no long text), for spreadsheets
  doctor_prompts.jsonl    the exact doctor input for every case, with the 3D click and without it
avatar_3d_reading/
  clicks_3d_130.csv       the 130 recorded avatar clicks with their raw 3D values
  click_readings.csv      three LLMs reading each raw click into a body part and side
results/
  doctor_answers_3d.csv   5 doctors' answers with the 3D click, median judge scores, reasoning scores
  doctor_answers_no3d.csv the same doctors without the click (ablation)
  judge_scores.csv        3 judges' scores (0/1/2) and median for 76,454 (true, predicted) diagnosis pairs
  failure_causes.csv      main cause of each wrong answer (LLM reviewer)
prompts/
  doctor_prompt.txt  judge_diagnosis_prompt.txt  judge_reasoning_prompt.txt
scripts/
  evaluate.py             score your own model's answers
  fetch_case_text.py      download the case-report text for PubMed / Open-Patients cases
pipeline/                 the code that built SPRAIN and ran the experiments, by paper section (see pipeline/README.md)
```

---

## One record of `data/sprain.jsonl`

```json
{
  "id": "2397423-1",
  "source": "PMC-Patients",
  "pmid": 18482445,
  "title": "Dislocation of the fibular head in an unusual sports injury: a case report",
  "case_text": "A 20-year-old man was tackled whilst playing football. ...",
  "sport": "football (code unspecified)", "sport_group": "soccer/football",
  "age": 20, "sex": "M", "onset": "acute", "treatment": "surgical",
  "diagnosis": "proximal tibiofibular joint dislocation",
  "region": "knee", "spot": "knee_outer_below", "spot_name": "outer knee just below the joint (fibular head)",
  "side": "right", "side_source": "text", "rarity": "common",
  "click_3d": {"click_id": 106, "bone": "calf_r", "hit_point": "747.892 -754.867 46.902",
               "hit_normal": "0.633 -0.774 -0.007", "bone_start": "741.774 -750.496 54.151",
               "actor_forward": "-0.995 -0.096 0.0", "actor_right": "0.096 -0.995 0.0", "raw": "CLICK3D,calf_r,..."},
  "click_reading": {"vote": "front of the calf, right", "gemma-4-31b": "...", "qwen3.8-27b": "...",
                    "gpt-oss-120b": "...", "region_correct": true, "side_correct": true},
  "patient_facts": "PATIENT FACT SHEET ...",
  "dialogue": {
    "opening_message": "I'm a 20-year-old man and I play football. I was tackled during a game and felt a \"pop\" ...",
    "turns": [
      {"kind": "click", "doctor": "Please click on the 3D body model on the spot where it hurts.",
       "patient": "(clicks on the 3D body model)",
       "system": "[3D click recorded] Automatic reading of the clicked spot: front of the calf, right side."},
      {"kind": "age", "doctor": "How old are you?", "patient": "I'm 20."}
    ]
  }
}
```

| Field | Meaning |
|---|---|
| `diagnosis` | reference diagnosis from the case report (the label) |
| `side` | `left`, `right` or `middle`; `side_source` says whether it was stated in the report (`text`), assigned at random (`random`) or midline (`middle`) |
| `spot`, `spot_name`, `region` | the avatar spot linked to the case: two independent annotators (keyword rules and Gemma-4-31B) must agree on region and side; the spot is the LLM annotator's |
| `click_3d` | raw values returned by the Unreal Engine 5 click: bone hit, hit point, surface normal, start of the bone, avatar orientation |
| `click_reading.vote` | majority vote of three LLMs reading the raw click; this text is what the doctor sees |
| `patient_facts` | what the simulated patient knows, written by Gemma-4-31B from the case report (diagnosis and test results removed) |
| `dialogue` | the full consultation: the doctor turns are a fixed script, the patient answers are generated by Gemma-4-31B from the fact sheet; every case has one dialogue shared by all doctors |
| `case_text` | original report text, included for PMC-Patients cases; `null` for PubMed and Open-Patients (see below) |

**Case text.** For licensing reasons the original text of PubMed abstracts and of the Open-Patients case is not
redistributed here. Download it from the public sources with:

```bash
python scripts/fetch_case_text.py          # -> data/case_texts.jsonl
```

The benchmark itself (labels, clicks and dialogues) does not need the case text.

---

## Quick start

```python
import json
cases = [json.loads(l) for l in open("data/sprain.jsonl", encoding="utf-8")]
c = cases[0]
print(c["diagnosis"], "|", c["click_reading"]["vote"])
print(c["dialogue"]["opening_message"])
for t in c["dialogue"]["turns"][:3]:
    print("Doctor:", t["doctor"]); print("Patient:", t["patient"], t.get("system", ""))
```

or with pandas: `pd.read_csv("data/sprain_cases.csv")`.

---

## Evaluating a new model

1. **Get the inputs.** `data/doctor_prompts.jsonl` has, for every case, `prompt_3d` (with the click) and
   `prompt_no3d` (without it). They ask for a short reasoning, three ranked diagnoses and the injured location.
2. **Run your model** on each prompt and save one row per case:

   | id | dx1 | dx2 | dx3 | location |
   |---|---|---|---|---|
   | 2397423-1 | fibular head dislocation | lateral collateral ligament sprain | ... | right outer knee |

3. **Score it:**
   ```bash
   python scripts/evaluate.py my_answers.csv
   ```
   It reports Exact@1, Exact@3, Close@3, Exact@3 by rarity, Side accuracy and Dx+Side (correct diagnosis on the
   correct side), the measures of the paper.

**How diagnoses are scored.** Three LLM judges (Phi-4, Mistral-Small-24B, Llama-3.3-70B) score each predicted
diagnosis against the reference with `prompts/judge_diagnosis_prompt.txt`: 2 = same injury and structure,
1 = close (right structure, other injury type, or a neighbouring structure), 0 = different. The final score is the
**median of the three judges**. *Exact@k* / *Close@k* are the shares of cases with a score of 2 / at least 1 among the
first *k* diagnoses. `results/judge_scores.csv` already holds the scores of 76,454 pairs; `evaluate.py` uses it and
writes any new pair to `unscored_pairs.csv`, which you score with the same prompt and three judges (new pairs count as
0 until then).

Check: `python scripts/evaluate.py results/doctor_answers_3d.csv --doctor qwen3.8-27b` reproduces the paper's numbers
for that doctor (Exact@3 21.1, Close@3 48.6, Side 99.9).

---

## Baseline results (from the paper)

With the 3D click (exact top-3 / close top-3 / correct side / correct diagnosis on the correct side, %):

| Doctor | Exact@3 | Close@3 | Side | Dx+Side Exact@3 |
|---|---|---|---|---|
| Llama-3.1-8B | 9.8 | 33.4 | 99.0 | 9.1 |
| MedGemma-4B | 10.8 | 33.6 | 99.9 | 10.8 |
| Qwen3-8B † | 12.9 | 37.7 | 99.8 | 12.7 |
| MedGemma-27B | 16.4 | 44.7 | 99.8 | 16.3 |
| Qwen3.8-27B | 21.1 | 48.6 | 99.9 | 21.1 |

Without the click, correct side drops to 23–61% and correct diagnoses on the correct side are 1.7–4.1 times less
frequent. † Qwen3-8B: computed on the 1,816 cases where both its runs finished.

---

## Code

The full pipeline (case collection, 3D click reading, case linking, dialogue generation, doctors, judges, analysis)
is in [`pipeline/`](pipeline/), ordered by paper section.

## Intended use and limitations

SPRAIN is for **research on LLM evaluation only**. It is **not** a medical device and must not be used for diagnosis
or treatment. Patients are simulated from published case reports; scores come from LLM judges without clinician
adjudication; the side of 636 cases was assigned at random.

## License

See [LICENSE.md](LICENSE.md). The case reports come from PubMed, PMC-Patients and Open-Patients; please also follow
their terms of use.

## Citation

Paper accepted at WSDM 2027 (Short Paper). The citation will be added after publication.
