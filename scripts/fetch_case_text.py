"""
Download the original case-report text for the SPRAIN cases whose text is not stored in this repository
(PubMed abstracts and the one Open-Patients case), from their public sources.

    python scripts/fetch_case_text.py                  # -> data/case_texts.jsonl  ({"id", "source", "case_text"})
    python scripts/fetch_case_text.py --api_key KEY    # optional free NCBI API key: about 3x faster

PubMed abstracts are fetched by PMID with the NCBI E-utilities (standard library only, internet required).
The Open-Patients case is read from the Hugging Face dataset ncbi/Open-Patients if the `datasets` package is installed.
PMC-Patients cases already have their text in data/sprain.jsonl (field case_text).
"""
import argparse, json, os, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def fetch_pubmed(pmids, api_key=None, batch=200):
    texts = {}
    for i in range(0, len(pmids), batch):
        q = {"db": "pubmed", "id": ",".join(map(str, pmids[i:i + batch])), "retmode": "xml"}
        if api_key:
            q["api_key"] = api_key
        with urllib.request.urlopen(EFETCH + "?" + urllib.parse.urlencode(q), timeout=60) as r:
            root = ET.fromstring(r.read())
        for art in root.iter("PubmedArticle"):
            pmid = art.findtext(".//PMID")
            parts = []
            for a in art.iter("AbstractText"):
                label = a.get("Label")
                body = "".join(a.itertext()).strip()
                parts.append(f"{label}: {body}" if label else body)
            texts[int(pmid)] = "\n".join(parts)
        print(f"  {min(i + batch, len(pmids))}/{len(pmids)} PubMed records")
        time.sleep(0.15 if api_key else 0.4)
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api_key", default=None)
    a = ap.parse_args()
    cases = [json.loads(l) for l in open(os.path.join(ROOT, "data", "sprain.jsonl"), encoding="utf-8")]
    need = [c for c in cases if not c["case_text"]]
    pm = [c for c in need if c["source"] == "PubMed" and c["pmid"]]
    texts = fetch_pubmed(sorted({c["pmid"] for c in pm}), a.api_key)

    out = [{"id": c["id"], "source": c["source"], "case_text": texts.get(c["pmid"], "")} for c in pm]
    op = [c for c in need if c["source"] == "Open-Patients"]
    if op:
        try:
            from datasets import load_dataset
            ds = {r["_id"]: r["description"] for r in load_dataset("ncbi/Open-Patients", split="train")}
            out += [{"id": c["id"], "source": c["source"], "case_text": ds.get(c["id"], "")} for c in op]
        except Exception as e:  # noqa: BLE001
            print(f"  Open-Patients case skipped ({e}); install `datasets` to fetch it")
    with open(os.path.join(ROOT, "data", "case_texts.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote data/case_texts.jsonl: {sum(1 for r in out if r['case_text'])} of {len(out)} with text")


if __name__ == "__main__":
    main()
