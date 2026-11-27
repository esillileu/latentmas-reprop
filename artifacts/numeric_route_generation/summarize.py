"""Join reviewed path labels to raw generations and compute within-seed pairs."""
import csv
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def tokens(s):
    return re.findall(r"\w+|[^\w\s]", re.sub(r"\d+(?:\.\d+)?", "NUM", s.lower()))


def save(name, rows):
    with (ROOT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    with (ROOT / "review.csv").open() as f:
        labels = {(r["file"], int(r["row"])): r for r in csv.DictReader(f)}
    rows = []
    comparisons = []
    for path in sorted(ROOT.glob("*_*_*.json")):
        initial = json.loads(path.read_text())
        ext = ROOT / "extended" / path.name
        batch = json.loads(ext.read_text()) if ext.exists() else initial
        for i, item in enumerate(batch):
            r = labels[path.name, i]
            row = {k: item[k] for k in ("sample","alignment","condition","seed","value","complete","has_close")}
            field = item["final"]
            boxes = re.findall(r"\\boxed\s*\{\s*(?:\\\$|\$)?\s*(\d+)",field)
            gold = 2*(item["value"]-7) if item["sample"]==0 else int(item["value"]/7.5)+1
            row.update(initial_complete=initial[i]["complete"], file=path.name, row=i, n_tokens=len(item["token_ids"]), generated_open="<think>" in item["text"], gold=gold, boxed=boxes[-1] if boxes else "", correct=bool(boxes and int(boxes[-1])==gold), mid_route=r["mid_route"], final_route=r["final_route"])
            rows.append(row)
            orig=16 if item["sample"]==0 else 90
            if item["value"]==orig:
                continue
            j, ref=next((j,ref) for j,ref in enumerate(batch) if ref["condition"]==item["condition"] and ref["value"]==orig)
            pair={k:row[k] for k in ("sample","alignment","condition","seed","value")}
            for field, key in (("reasoning","mid_route"),("final","final_route")):
                ok=bool(r[key] and labels[path.name,j][key])
                pair[field+"_match"]=int(r[key]==labels[path.name,j][key]) if ok else ""
                a,b=tokens(item[field]),tokens(ref[field])
                pair[field+"_similarity"]=round(SequenceMatcher(None,a,b,autojunk=False).ratio(),4) if a and b and ok else ""
            comparisons.append(pair)
    assert len(rows)==120 and len(labels)==120 and len(comparisons)==90
    save("outputs.csv",rows)
    save("pairs.csv",comparisons)
    summaries=[]
    for group in sorted({(r["sample"],r["alignment"],r["condition"]) for r in rows}):
        def belongs(r):
            return (r["sample"],r["alignment"],r["condition"])==group
        batch=[r for r in rows if belongs(r)]
        pairs=[r for r in comparisons if belongs(r)]
        s=dict(zip(("sample","alignment","condition"),group,strict=True))
        s.update(completed_at_2048=sum(r["initial_complete"] for r in batch),completed=sum(r["complete"] for r in batch),closed=sum(r["has_close"] for r in batch),correct=sum(r["correct"] for r in batch))
        for field in ("reasoning","final"):
            matched=[p[field+"_match"] for p in pairs if p[field+"_match"]!=""]
            sims=[p[field+"_similarity"] for p in pairs if p[field+"_similarity"]!=""]
            s[field+"_matches"]=sum(matched)
            s[field+"_available"]=len(matched)
            s[field+"_similarity"]=round(mean(sims),3) if sims else ""
        summaries.append(s)
    save("summary.csv",summaries)


if __name__=="__main__":
    main()
