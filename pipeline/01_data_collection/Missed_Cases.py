"""Step 1c - find sports-related cases in NCBI Open-Patients that are NOT already in PMC-Patients.

Keeps the Open-Patients records that (a) do not come from PMC-Patients, which was searched separately, and
(b) mention a sport or athlete word. It also marks whether a sport word and an injury event appear in the
same sentence (column sport_injury_linked). Exam-style vignettes (e.g. USMLE questions) are kept here and
removed later by the "no exam vignettes" filter.

Inputs : Open-Patients.jsonl  (from https://huggingface.co/datasets/ncbi/Open-Patients;
                               one JSON object per line with "_id" and "description"; .parquet also works)
         pmc_sports.csv       (output of PMC.py; only used to skip duplicates, or "none")
Output : open_patients_sports.csv  (_id, source, sport_injury_linked, patient)

    python Missed_Cases.py                                          # default file names, current folder
    python Missed_Cases.py Open-Patients.jsonl pmc_sports.csv open_patients_sports.csv
"""
import json, re, sys
import pandas as pd

# Sport / injury-event patterns, the same as in pubmed_sports_cases.py
# (PMC.py uses a broader first-pass word list)
SPORT = (r"\bathletes?\b(?!'s foot)|\bsports?\b(?! utility)|sporting|"
         r"\b(?:basketball|football(?:er)?|soccer|baseball|softball|tennis|volleyball|hockey|rugby|"
         r"cricket|badminton|handball|lacrosse|netball|squash|golf|gymnast\w*|wrestl\w*|boxing|boxer|"
         r"judo|karate|taekwondo|martial arts?|fencing|rowing|skiing|skier|snowboard\w*|skateboard\w*|"
         r"surfing|rock climb\w*|bouldering|trampoline|cheerlead\w*|parkour|marathon|jogging|jogger|runner|"
         r"sprint(?:er|ing)|track and field|weightlift\w*|powerlift\w*|crossfit|ballet|dancer|"
         r"tackle[d]?|pitcher|goalkeeper|goalie|bench press|squats?|deadlift\w*|horseback|equestrian|"
         r"wakeboard\w*|triathl\w*|cyclist|swimmer)\b|\bcompetitive \w+|practi[cs]ing sports?|"
         r"\bplaying (?:a )?(?:game|match)\b|"
         r"\b(?:running|cycling|swimming|diving)\b(?= (?:race|competition|training|practice|session|event))")
EVENT = (r"\binjur\w*|\bfell\b|\bfall\b|twist\w*|tackl\w*|collid\w*|collision|\bhit\b|struck|kicked|"
         r"landed|landing|jump\w*|\bpop\b|popping|fractur\w*|\btear\b|\btore\b|\btorn\b|sprain\w*|strain\w*|"
         r"dislocat\w*|subluxat\w*|ruptur\w*|trauma\w*|\bpain\b|swelling|concussion|blow to")
BACKGROUND = (r"as a child|in (?:his|her) youth|former(?:ly)?|retired|used to|years ago|avid|enjoy(?:s|ed)|"
              r"hobby|hobbies|keen|stopped|unable to (?:play|participate)|"
              r"could not (?:play|participate)|difficulty (?:in )?(?:playing|running)")
FALSE_SPORT = (r"\w+[- ]ball[- ]sized|peritoneal dialysis|sports? utility vehicle|climbing stairs|"
               r"cell cycl\w*|cycling of")


def clean(t):
    return re.sub(FALSE_SPORT, " ", t, flags=re.I)


def linked(t):
    for s in re.split(r"(?<=[.!?])\s+|\n", t):
        if re.search(SPORT, s, re.I) and re.search(EVENT, s, re.I) and not re.search(BACKGROUND, s, re.I):
            return True
    return False


def source_of(_id):
    # e.g. "trec-cds-2014-1" -> "trec-cds-2014"; "pmc-1234567-1" -> "pmc"
    if str(_id).lower().startswith("pmc"):
        return "pmc"
    p = str(_id).split("-")
    return "-".join(p[:-1]) if len(p) > 1 and p[-1].isdigit() else p[0]


def load(path):
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # skip a truncated last line
    return pd.DataFrame(rows)


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "Open-Patients.jsonl"
    pmc_path = sys.argv[2] if len(sys.argv) > 2 else "pmc_sports.csv"
    out = sys.argv[3] if len(sys.argv) > 3 else "open_patients_sports.csv"
    df = load(src)
    text_col = "description" if "description" in df else df.columns[-1]
    df["source"] = df["_id"].map(source_of)
    print("Records per source:")
    print(df.source.value_counts().to_string(), "\n")
    df = df[df.source != "pmc"].copy()   # PMC-Patients already searched earlier
    # Skip records already in your PMC-Patients set (match on patient_uid inside the _id)
    if pmc_path.lower() != "none":
        known = set(pd.read_csv(pmc_path, usecols=["patient_uid"]).patient_uid.astype(str))
        def uid(i):
            m = re.search(r"(\d+-\d+)$", str(i))   # PMC-Patients uid looks like "7665777-1"
            return m.group(1) if m and str(i).lower().startswith("pmc") else None
        df["in_pmc_patients"] = df["_id"].map(uid).isin(known)
    else:
        df["in_pmc_patients"] = False

    t = df[text_col].astype(str).map(clean)
    df["sport_mention"] = t.str.contains(SPORT, case=False, regex=True)
    df["sport_injury_linked"] = t.map(linked)

    cand = df[df.sport_mention & ~df.in_pmc_patients].copy()
    cand = cand.rename(columns={text_col: "patient"})
    cand[["_id", "source", "sport_injury_linked", "patient"]].to_csv(out, index=False, encoding="utf-8")

    print("Mention a sport:", int(df.sport_mention.sum()))
    print("Already in your PMC-Patients file (skipped):", int((df.sport_mention & df.in_pmc_patients).sum()))
    print("New candidates written:", len(cand), "->", out)
    print(cand.groupby("source").sport_injury_linked.agg(["count", "sum"])
              .rename(columns={"count": "candidates", "sum": "sport+injury in same sentence"}).to_string())