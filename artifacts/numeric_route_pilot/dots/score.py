"""Join reviewed method labels and score each variant against its same-seed original."""
import csv
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent

def masked(s):
    return re.findall(r"\w+|[^\w\s]", re.sub(r"\d+(?:\.\d+)?", "NUM", s.lower()))

with (root / "methods.csv").open() as f:
    methods = {(r['file'],int(r['value'])):r['method'] for r in csv.DictReader(f)}
outputs = []
pairs = []
for f in sorted(root.glob('*_4[123].json')):
    batch = json.loads(f.read_text())
    assert len(batch)==4
    scored = []
    for r in batch:
        if r['condition'] == 'dots':
            assert r['prefill_suffix_ids']==[151667]+[13]*20+[151668]
        else:
            audit = r['zero_prefill']
            assert r['condition'] == root.name
            assert audit['opening_think'] == (root.name == 'zero_with_think')
            assert audit['zero_positions'] == 20 and audit['input_abs_max'] == 0
            assert audit['width'] == 5120 and audit['closing_token'] == 151668
            assert audit['last_layer_value_abs_max'] > 0
        matches = re.findall(r"\\boxed\s*\{\s*(?:\\?\$)?\s*(\d+)",r['text'])
        ans=int(matches[-1]) if matches else None
        v=r['value']
        egg=r['sample']==0
        gold=2*(v-7) if egg else round(v/7.5)+1
        decision='sell remainder' if egg else ('first positive' if ans==gold else 'break-even' if ans==gold-1 else 'other')
        row={'sample':r['sample'],'seed':r['seed'],'value':v,'method':methods[f.name,v],
             'decision':decision,'answer':ans,'gold':gold,'correct':ans==gold,'complete':r['complete'],
             'generated_think_marker': bool({151667,151668}.intersection(r['token_ids'])),'file':f.name}
        outputs.append(row)
        scored.append((row,r['text']))
    (ref,reftext),=[(r,t) for r,t in scored if r['value'] in (16,90)]
    for r,t in scored:
        if r is ref:continue
        pairs.append({'sample':r['sample'],'seed':r['seed'],'value':r['value'],
                      'method_match':int(r['method']==ref['method']),
                      'route_match':int((r['method'],r['decision'])==(ref['method'],ref['decision'])),
                      'masked_similarity':round(SequenceMatcher(None,masked(reftext),masked(t),autojunk=False).ratio(),4)})
assert len(outputs)==24 and len(pairs)==18
for name,rows in [('outputs',outputs),('pairs',pairs)]:
    with (root/f'{name}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
