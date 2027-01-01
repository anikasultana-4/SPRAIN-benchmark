"""Step 1a - find sports-injury case reports in PubMed that are NOT already in PMC-Patients.

Python 3.9+, standard library only (nothing to install); needs internet access to NCBI.
Edit the settings block below if needed, then run:  python pubmed_sports_cases.py

What it does
  1. Searches PubMed: sports / athlete / athletic-injury terms AND "Case Reports"[pt], one year at a time
     (PubMed only returns 10,000 ids per search, so splitting by year gets all of them).
  2. Downloads title, abstract, MeSH terms, journal, year, PMCID for every hit.
  3. Removes papers already in PMC-Patients (matched on PMID).
  4. For papers that are open access in PMC, downloads the full text and pulls out the
     "Case presentation / Case report" section (much richer than the abstract).
  5. Flags likely sports injuries with the same regex used for PMC-Patients and Open-Patients.

Outputs (in OUT_DIR)
  pubmed_sports_all.csv         every new paper found
  pubmed_sports_candidates.csv  candidates for labelling (Athletic Injuries MeSH or sport + injury in one sentence)
  pubmed_search_summary.json    counts at every step (total hits, already in PMC-Patients, new, candidates)
  pubmed_cache/                 progress files - if it stops, just run again and it resumes
"""
import csv, json, os, re, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

# ------------------------------------------------------------------ settings
OUT_DIR = "."   # where the outputs and the cache go
# PMC-Patients file(s), used only to skip duplicates. Any CSV/JSON(L) with a "PMID" column
# or a "patient_uid" like "7665777-1" works. Missing files are skipped.
PMC_PATIENTS_FILES = [
    "PMC-Patients.csv",
    "pmc_sports.csv",
]
EMAIL = ""      # NCBI asks for a contact email (optional but polite)
API_KEY = ""    # optional: free key from your NCBI account -> 3x faster
YEAR_FROM, YEAR_TO = 1975, 2026
GET_FULL_TEXT = True   # False = abstracts only (much faster)
# ---------------------------------------------------------------------------

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
DELAY = 0.12 if API_KEY else 0.36
CACHE = os.path.join(OUT_DIR, "pubmed_cache")
os.makedirs(CACHE, exist_ok=True)

SPORT_TERMS = [
    '"Athletic Injuries"[Mesh]', '"Sports"[Mesh]', '"Athletes"[Mesh]', '"Sports Medicine"[Mesh]',
    'athlete*[tiab]', 'sport*[tiab]', 'football*[tiab]', 'soccer[tiab]', 'basketball[tiab]',
    'baseball[tiab]', 'rugby[tiab]', 'tennis[tiab]', 'volleyball[tiab]', 'hockey[tiab]', 'cricket[tiab]',
    'handball[tiab]', 'lacrosse[tiab]', 'gymnast*[tiab]', 'wrestl*[tiab]', 'boxing[tiab]', 'boxer*[tiab]',
    'judo[tiab]', 'karate[tiab]', 'taekwondo[tiab]', '"martial arts"[tiab]', 'skiing[tiab]', 'skier*[tiab]',
    'snowboard*[tiab]', 'skateboard*[tiab]', 'surfing[tiab]', '"rock climbing"[tiab]', 'trampoline[tiab]',
    'cheerlead*[tiab]', 'marathon*[tiab]', 'jogging[tiab]', 'runner*[tiab]', 'weightlift*[tiab]',
    'powerlift*[tiab]', 'crossfit[tiab]', 'ballet[tiab]', 'dancer*[tiab]', 'golf*[tiab]', 'cyclist*[tiab]',
    'swimmer*[tiab]', 'triathl*[tiab]', 'equestrian[tiab]', 'horseback[tiab]', 'badminton[tiab]',
    'squash[tiab]', 'netball[tiab]', 'fencing[tiab]', 'rowing[tiab]', 'polo[tiab]', 'kickboxing[tiab]',
]
BASE_QUERY = "(" + " OR ".join(SPORT_TERMS) + ') AND "Case Reports"[pt]'

# same patterns as the PMC-Patients / Open-Patients filters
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


def linked(t):
    t = re.sub(FALSE_SPORT, " ", t, flags=re.I)
    for s in re.split(r"(?<=[.!?])\s+|\n", t):
        if re.search(SPORT, s, re.I) and re.search(EVENT, s, re.I) and not re.search(BACKGROUND, s, re.I):
            return True
    return False


# ------------------------------------------------------------------ NCBI helpers
def call(util, params, tries=6):
    params = dict(params, tool="sports_case_finder")
    if EMAIL:
        params["email"] = EMAIL
    if API_KEY:
        params["api_key"] = API_KEY
    data = urllib.parse.urlencode(params).encode()
    for i in range(tries):
        try:
            time.sleep(DELAY)
            with urllib.request.urlopen(EUTILS + util, data=data, timeout=120) as r:
                return r.read()
        except Exception as e:
            wait = 2 ** i
            print(f"   network error ({e}); retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"NCBI request failed: {util}")


def search_year(year):
    q = f"{BASE_QUERY} AND {year}[dp]"
    r = json.loads(call("esearch.fcgi", dict(db="pubmed", term=q, retmax=10000, retmode="json")))
    ids = r["esearchresult"]["idlist"]
    n = int(r["esearchresult"]["count"])
    if n > 10000:  # split the year by month if ever needed
        ids = []
        for m in range(1, 13):
            qm = f"{BASE_QUERY} AND {year}/{m:02d}[dp]"
            rm = json.loads(call("esearch.fcgi", dict(db="pubmed", term=qm, retmax=10000, retmode="json")))
            ids += rm["esearchresult"]["idlist"]
    return ids


def text_of(el):
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def parse_pubmed(xml):
    out = []
    for art in ET.fromstring(xml).iter("PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID")
        title = text_of(art.find(".//ArticleTitle"))
        parts = []
        for a in art.findall(".//Abstract/AbstractText"):
            lab = a.get("Label")
            parts.append((lab + ": " if lab else "") + text_of(a))
        mesh = [text_of(m.find("DescriptorName")) for m in art.findall(".//MeshHeading")]
        pmcid = ""
        for aid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if aid.get("IdType") == "pmc":
                pmcid = (aid.text or "").strip()
        year = (art.findtext(".//PubDate/Year") or art.findtext(".//PubDate/MedlineDate") or "")[:4]
        out.append(dict(pmid=pmid, pmcid=pmcid, year=year,
                        journal=art.findtext(".//Journal/Title") or "",
                        title=title, abstract=" ".join(parts), mesh="; ".join(mesh)))
    return out


CASE_SEC = re.compile(r"case|patient|clinical (?:presentation|history|summary|findings)|presentation|history", re.I)
STOP_SEC = re.compile(r"discussion|conclusion|literature|review|learning|take[- ]home|summary of|acknowledg|reference|funding|conflict|consent|disclosure|ethic", re.I)
DROP_TAGS = {"fig", "table-wrap", "boxed-text", "fn-group", "supplementary-material", "disp-formula", "ref-list"}


def _clean_tree(el):
    """Remove figures, tables, boxed 'take-home message' panels and citation numbers."""
    for parent in list(el.iter()):
        kids = list(parent)
        for i, ch in enumerate(kids):
            drop = ch.tag in DROP_TAGS or (ch.tag == "xref" and ch.get("ref-type") in ("bibr", "fig", "table"))
            if not drop:
                continue
            tail = ch.tail or ""
            cur = list(parent)
            j = cur.index(ch)
            if j > 0:
                cur[j - 1].tail = (cur[j - 1].tail or "") + tail
            else:
                parent.text = (parent.text or "") + tail
            parent.remove(ch)


def _sec_text(sec, depth=0):
    """Section text with headings on their own line and blank lines between paragraphs."""
    out = []
    t = text_of(sec.find("title"))
    if t:
        out.append(t)
    for ch in sec:
        if ch.tag == "p":
            out.append(text_of(ch))
        elif ch.tag == "sec":
            out.append(_sec_text(ch, depth + 1))
        elif ch.tag in ("list",):
            out.extend("- " + text_of(li) for li in ch.iter("list-item"))
    out = [_tidy(x) for x in out]
    return "\n\n".join(x for x in out if x)


def _tidy(x):
    x = re.sub(r"[\(\[]\s*[,;\u2013\-\s]*[\)\]]", "", x)   # empty () [] left by removed refs/figs
    x = re.sub(r"\s+([.,;:])", r"\1", x)
    x = re.sub(r"[,;]+([.,;:])", r"\1", x)                   # "pain,." -> "pain."
    return re.sub(r"[ \t]{2,}", " ", x).strip()


def parse_pmc(xml):
    """Return {pmcid: case_text} for open-access full texts.

    Takes every top-level body section from the first case-like heading
    (Case report / Case presentation / History of presentation ...) up to the
    Discussion/Conclusion, so Investigations, Management, Outcome etc. are kept.
    """
    res = {}
    for art in ET.fromstring(xml).iter("article"):
        pmcid = ""
        for aid in art.iter("article-id"):
            if aid.get("pub-id-type") in ("pmc", "pmcid"):
                pmcid = "PMC" + (aid.text or "").replace("PMC", "").strip()
        body = art.find("body")
        if not pmcid or body is None:
            continue
        _clean_tree(body)
        chunks, on = [], False
        for sec in body.findall("sec"):
            t = text_of(sec.find("title"))
            if not on and CASE_SEC.search(t) and not STOP_SEC.search(t) and not re.search(r"introduction|background|method", t, re.I):
                on = True
            elif on and STOP_SEC.search(t):
                break
            if on:
                chunks.append(_sec_text(sec))
        if chunks:
            res[pmcid] = "\n\n".join(chunks)[:30000]
    return res


# ------------------------------------------------------------------ steps
def load_known_pmids():
    known = set()
    for path in PMC_PATIENTS_FILES:
        if not os.path.exists(path):
            print("  (skip, not found)", path)
            continue
        n0 = len(known)
        if path.lower().endswith(".csv"):
            csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
            with open(path, encoding="utf-8", errors="ignore", newline="") as f:
                for row in csv.DictReader(f):
                    p = row.get("PMID") or row.get("pmid") or ""
                    uid = row.get("patient_uid") or ""
                    if p.strip().isdigit():
                        known.add(p.strip())
                    elif re.match(r"\d+-\d+$", uid):
                        known.add(uid.split("-")[0])
        else:  # json / jsonl
            with open(path, encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            for m in re.finditer(r'"(?:PMID|pmid)"\s*:\s*"?(\d+)', txt):
                known.add(m.group(1))
            for m in re.finditer(r'"patient_uid"\s*:\s*"(\d+)-\d+"', txt):
                known.add(m.group(1))
        print(f"  {os.path.basename(path)}: {len(known) - n0:,} PMIDs")
    return known


def step_search():
    path = os.path.join(CACHE, "pmids_by_year.json")
    done = json.load(open(path)) if os.path.exists(path) else {}
    for y in range(YEAR_FROM, YEAR_TO + 1):
        if str(y) in done:
            continue
        done[str(y)] = search_year(y)
        print(f"  {y}: {len(done[str(y)]):,} case reports")
        json.dump(done, open(path, "w"))
    ids = sorted({i for v in done.values() for i in v}, key=int)
    print(f"  total PubMed hits: {len(ids):,}")
    return ids


def step_abstracts(ids):
    path = os.path.join(CACHE, "abstracts.jsonl")
    have = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    have.add(json.loads(line)["pmid"])
                except Exception:
                    pass
    todo = [i for i in ids if i not in have]
    print(f"  {len(have):,} already downloaded, {len(todo):,} to go")
    with open(path, "a", encoding="utf-8") as f:
        for k in range(0, len(todo), 200):
            batch = todo[k:k + 200]
            recs = parse_pubmed(call("efetch.fcgi", dict(db="pubmed", id=",".join(batch), retmode="xml")))
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  abstracts {min(k + 200, len(todo)):,}/{len(todo):,}")
    recs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line); recs[r["pmid"]] = r
            except Exception:
                pass
    return recs


def step_fulltext(pmcids):
    path = os.path.join(CACHE, "fulltext_v2.jsonl")
    have = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line); have[r["pmcid"]] = r["case_text"]
                except Exception:
                    pass
    todo = [p for p in pmcids if p not in have]
    print(f"  {len(have):,} already checked, {len(todo):,} to go")
    with open(path, "a", encoding="utf-8") as f:
        for k in range(0, len(todo), 40):
            batch = todo[k:k + 40]
            try:
                got = parse_pmc(call("efetch.fcgi", dict(db="pmc", id=",".join(p.replace("PMC", "") for p in batch),
                                                         retmode="xml")))
            except ET.ParseError:
                got = {}
            for p in batch:  # record misses too so we don't retry them
                have[p] = got.get(p, "")
                f.write(json.dumps({"pmcid": p, "case_text": have[p]}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  full text {min(k + 40, len(todo)):,}/{len(todo):,}")
    return have


def main():
    print("1/5 Loading PMC-Patients PMIDs to skip...")
    known = load_known_pmids()
    print(f"  {len(known):,} known PMIDs\n\n2/5 Searching PubMed by year...")
    ids = step_search()
    new_ids = [i for i in ids if i not in known]
    print(f"  {len(ids) - len(new_ids):,} already in PMC-Patients -> {len(new_ids):,} new\n\n3/5 Downloading abstracts...")
    recs = step_abstracts(new_ids)

    full = {}
    if GET_FULL_TEXT:
        pmcids = sorted({r["pmcid"] for r in recs.values() if r["pmcid"]})
        print(f"\n4/5 Full text for {len(pmcids):,} papers that are in PMC...")
        full = step_fulltext(pmcids)
    else:
        print("\n4/5 Full text skipped")

    print("\n5/5 Flagging sports injuries and writing CSVs...")
    cols = ["pmid", "pmcid", "year", "journal", "title", "athletic_injuries_mesh", "regex_linked",
            "text_source", "mesh", "abstract", "case_text"]
    rows, cands = [], []
    for pmid in new_ids:
        r = recs.get(pmid)
        if not r:
            continue
        case = full.get(r["pmcid"], "") if r["pmcid"] else ""
        text = " ".join([r["title"], r["abstract"], case])
        row = dict(r, case_text=case,
                   text_source="full_text_case_section" if case else ("abstract" if r["abstract"] else "title_only"),
                   athletic_injuries_mesh="Athletic Injuries" in r["mesh"],
                   regex_linked=linked(text))
        rows.append(row)
        if (row["athletic_injuries_mesh"] or row["regex_linked"]) and (r["abstract"] or case):
            cands.append(row)
    for name, data in [("pubmed_sports_all.csv", rows), ("pubmed_sports_candidates.csv", cands)]:
        p = os.path.join(OUT_DIR, name)
        with open(p, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(data)
        print(f"  wrote {len(data):,} rows -> {p}")
    summary = {"total_pubmed_hits": len(ids), "already_in_pmc_patients": len(ids) - len(new_ids),
               "new_papers": len(new_ids), "with_record": len(rows), "candidates": len(cands),
               "candidates_full_text": sum(1 for c in cands if c["case_text"]),
               "candidates_abstract_only": sum(1 for c in cands if not c["case_text"])}
    json.dump(summary, open(os.path.join(OUT_DIR, "pubmed_search_summary.json"), "w"), indent=2)
    print("\nDone.", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
