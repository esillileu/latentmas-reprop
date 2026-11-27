"""Score reviewed route labels within the same question, seed, and readout arm."""
import csv
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
with (root / "scores.csv").open() as stream:
    methods = {(r["source"], int(r["value"]), r["condition"]): r["method"]
               for r in csv.DictReader(stream)}
with (root / "closed_review.csv").open() as stream:
    methods.update({(r["source"], int(r["value"]), r["condition"]): r["method"]
                    for r in csv.DictReader(stream)})

def masked(text):
    return re.findall(r"\w+|[^\w\s]", re.sub(r"\d+(?:\.\d+)?", "NUM", text.lower()))

def save(name, rows):
    with (root / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

groups = defaultdict(list)
records = []
for path in sorted(root.glob("*_4[123].json")):
    batch = json.loads(path.read_text())
    for r in batch:
        q, v, condition = r["sample"], r["value"], r["condition"]
        setting = path.stem.split("_")[0]
        alignment = setting if setting in ("shared","off") else "on"
        gold = (v-7)*2 if q==0 else round(v/7.5)+1
        boxes = re.findall(r"\\boxed\s*\{\s*(?:\\?\$)?\s*(\d+)",r["text"])
        ans = int(boxes[-1]) if boxes else None
        decision = "sell remainder" if q==0 else ("first positive" if ans==gold else "break-even" if ans==gold-1 else "other")
        method = methods[path.name, v, condition]
        row = {"sample":q,"alignment":alignment,"condition":condition,"seed":r["seed"],"value":v,
               "method":method,"decision":decision,"answer":ans,"gold":gold,"complete":r["complete"],
               "generated_open":151667 in r["token_ids"],"generated_close":151668 in r["token_ids"],
               "source":path.name}
        groups[q,alignment,condition,r["seed"]].append((row,r["text"]))
        records.append(row)
assert len(records)==120 and len(methods)==120
pairs=[]
for (q,alignment,condition,seed), group in groups.items():
    (orig,ot),= [(r,t) for r,t in group if r["value"] in (16,90)]
    for row,text in group:
        if row is orig:continue
        pairs.append({"sample":q,"alignment":alignment,"condition":condition,"seed":seed,"value":row["value"],
                      "method_match":int(row["method"]==orig["method"]),
                      "route_match": int((row["method"],row["decision"]) == (orig["method"],orig["decision"])),
                      "masked_similarity":round(SequenceMatcher(None,masked(ot),masked(text),autojunk=False).ratio(),4)})
save("closed_outputs.csv", records)
save("closed_pairs.csv", pairs)
for q in [0,12]:
 for align,cond in [('shared','direct'),('off','visible'),('off','blocked'),('on','visible'),('on','blocked')]:
    rs=[r for r in records if (r['sample'],r['alignment'],r['condition'])==(q,align,cond)]
    ps=[r for r in pairs if (r['sample'],r['alignment'],r['condition'])==(q,align,cond)]
    print(q,align,cond,'matches',sum(p['route_match'] for p in ps),'accuracy',sum(r['answer']==r['gold'] for r in rs),'finished',sum(r['complete'] for r in rs),'open/close',sum(r['generated_open'] for r in rs),sum(r['generated_close'] for r in rs),'sim',round(mean(p['masked_similarity'] for p in ps),3))
