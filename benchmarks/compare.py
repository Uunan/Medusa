"""Paired output and residual diagnostics. Use only on complete runs."""
import json
from statistics import mean,median
import sys

def read(n):
    data=list(map(json.loads,open(f'reports/{n}.jsonl')))
    assert len(data)==60 and not any(r['error'] for r in data)
    return data

q=read("qwen")
for name in sys.argv[1:]:
    data=read(name)
    base="gemma" if name=="reverse" else "qwen"
    q=read(base)
    assert all(r['question']==s['question'] for r,s in zip(q,data))
    print(f'## {name}\n')
    changed=[r['id'] for r,s in zip(q,data) if r['answer']!=s['answer']]
    print(f'{base} ile harfiyen farklı {len(changed)} yanıt {changed}.\n')
    for i,d in enumerate(["G → Q","Q → G"] if name=="reverse" else ["Q → G","G → Q"]):
        ratios=[r['relative_delta'][i] for r in data]
        print(f'{d} göreli ekleme normu, medyan {median(ratios):.4f}, en yüksek {max(ratios):.4f}.\n')
    for flag in (True,False):
        rows=[r for r in data if (r['category']=='long')==flag]
        label='Uzun' if flag else 'Kısa'
        print(f'{label} istemlerde ilk token ortalaması {mean(r["ttft"] for r in rows):.3f} sn.\n')
