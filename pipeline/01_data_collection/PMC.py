"""Step 1b - find sports-injury candidates in PMC-Patients.

Keeps every PMC-Patients summary whose title or text mentions BOTH a sport/athlete word AND an injury word
(anywhere in the text). This is a deliberately broad first pass; the stricter rule (sport and injury event in
the same sentence) and the other filters are applied later, when the candidates are labelled.

Input : PMC-Patients.csv  (from https://huggingface.co/datasets/zhengyun21/PMC-Patients)
Output: pmc_sports.csv    (patient_uid, PMID, title, patient, age, gender)

    python PMC.py                                   # files in the current folder
    python PMC.py path/to/PMC-Patients.csv out.csv
"""
import sys
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "PMC-Patients.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "pmc_sports.csv"

df = pd.read_csv(src, encoding="utf-8")
df = df[["patient_uid", "PMID", "title", "patient", "age", "gender"]]
text = df["title"].fillna("") + " " + df["patient"].fillna("")

SPORT = (r"\bathletes?\b(?!'s foot)|\bsports?\b|sports-related|\bplaying (?:a )?(?:\w+ )?(?:game|match)|"
         r"\b(?:basketball|football|soccer|baseball|softball|tennis|volleyball|hockey|rugby|cricket|"
         r"badminton|handball|lacrosse|netball|squash|golf|gymnast\w*|wrestl\w*|boxing|judo|karate|"
         r"taekwondo|martial arts?|fencing|rowing|cycling|cyclist|skiing|skier|snowboard\w*|skateboard\w*|"
         r"surfing|climbing|climber|equestrian|horse riding|trampoline|cheerlead\w*|parkour|"
         r"swimm(?:er|ing)|marathon|jogg(?:er|ing)|sprint(?:er|ing)|track and field|weightlift\w*|"
         r"powerlift\w*|crossfit|ballet|dancer)\b|\brunners?\b(?! bean)")
INJURY = (r"\b(?:anterior|posterior) cruciate|\b[AP]CL\b|menisc\w*|rotator cuff|labr(?:al|um)|"
          r"\bsprain\w*|\bstrain(?:s|ed)?\b|hamstring|achilles|stress fracture|fracture\w*|"
          r"tendin\w*|tendon|dislocat\w*|subluxat\w*|concussion|patell\w*|ligament\w*|"
          r"\btear\b|\btorn\b|rupture\w*|contusion|impingement|bursitis|avulsion|osteochondral|"
          r"spondylolys\w*|osgood|plantar fasciitis|shin splints?|compartment syndrome|"
          r"pubalgia|groin|turf toe|apophysitis|\binjur\w*")

m = (text.str.contains(SPORT, case=False, regex=True)
     & text.str.contains(INJURY, case=False, regex=True))
sub = df[m]
print(f"PMC-Patients summaries: {len(df):,}")
print(f"sport + injury candidates: {len(sub):,} -> {out}")
sub.to_csv(out, index=False, encoding="utf-8")
