"""Contrast equal-size stratified panels with full rows sampled by id."""
from pathlib import Path
import json
import csv

def read(name):
    path=Path("reports")/(name+".jsonl")
    rows=[r for r in map(json.loads,path.open()) if r["id"]%6==0]
    assert [r["id"] for r in rows]==list(range(0,60,6))
    if name.endswith("_panel"):
        with path.with_suffix(".csv").open("w",newline="") as f:
            w=csv.DictWriter(f,rows[0])
            w.writeheader()
            w.writerows(rows)
        path.with_suffix(".json").write_text(json.dumps(rows,ensure_ascii=False,indent=1))
    return rows

q=read("qwen")
print("# 004 · Her kategorinin ilk sorusu\n")
print("Sıfır kazançlı kontrol de iki modeli ve bölünmüş Qwen ön geçişini çalıştırır. Eşleşme karşılaştırması ham yanıt üzerindedir. Bu küçük alt küme genel üstünlük ölçümü için yeterli değildir.\n")
print("|Sistem|Doğru / 10|Qwen ile farklı yanıt ID|İlk token ort. sn|Adım/sn|RSS MiB|")
print("|---|---:|---|---:|---:|---:|")
for name in ["gemma","qwen","control_panel","medusa","bounded-ridge_panel","orthogonal_panel"]+(["bounded-cca"] if Path("reports/bounded-cca.jsonl").exists() and len(Path("reports/bounded-cca.jsonl").read_text().splitlines())==60 else []):
    rs=read(name)
    assert all(r['question']==s['question'] for r,s in zip(q,rs))
    changes=[r['id'] for r,s in zip(q,rs) if r['answer']!=s['answer']]
    rate=sum(r["tokens"]-r["truncated"] for r in rs)/sum(r["seconds"]-r["ttft"] for r in rs)
    print(f'|{name}|{sum(r["correct"] for r in rs)}|{changes}|{sum(r["ttft"] for r in rs)/10:.3f}|{rate:.2f}|{max(r["peak_rss"] for r in rs)/2**20:.0f}|')
