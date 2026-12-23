"""Export a matched 10-item panel and per-question diagnostics for the full runs."""
from pathlib import Path
from statistics import mean
import json
import csv

root=Path("reports")
names=['gemma','qwen','reverse','alt-g','alt-q','attention_panel','innovation_panel','consensus','light']
def read(name):
    rows=list(map(json.loads,(root/(name+'.jsonl')).open()))
    panel=name.endswith('_panel')
    assert [r['id'] for r in rows]==list(range(0,60,6 if panel else 1))
    if panel:
        (root/(name+'.json')).write_text(json.dumps(rows,indent=1,ensure_ascii=False))
        with (root/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,rows[0])
            w.writeheader()
            w.writerows(rows)
    return {r['id']:r for r in rows}

if __name__=='__main__':
    data={n:read(n) for n in names}
    print('## Aynı on soruda karşılaştırma\n')
    print('Her kategorinin ilk sorusu. Kısa denemelerden tam test başarısı tahmin edilmemiştir. Bellek süreç boyunca en yüksek RSS değeridir.\n')
    print('|Profil|Doğru / 10|İlk token (sn)|Yanıt (sn)|Adım/sn|RSS MiB|Hata|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for n,a in data.items():
        assert all((r['question'],r['gold'])==(data['gemma'][i]['question'],data['gemma'][i]['gold']) for i,r in a.items())
        p=[a[i] for i in range(0,60,6)]
        speed=sum(r['tokens']-r['truncated'] for r in p)/sum(r['seconds']-r['ttft'] for r in p)
        print(f'|{n}|{sum(r["correct"] for r in p)}|{mean(r["ttft"] for r in p):.2f}|{mean(r["seconds"] for r in p):.2f}|{speed:.2f}|{max(r["peak_rss"] for r in p)/2**20:.0f}|{sum(r["error"] for r in p)}|')
    with (root/'paired.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','category','question','gold']+[n+'_'+k for n in names for k in ['answer','correct']])
        for i,r in data['gemma'].items():
            w.writerow([i,r['category'],r['question'],r['gold']]+[a.get(i,{}).get(k) for a in data.values() for k in ['answer','correct']])
    print('\n## Gemma ile farklar\n')
    for n in ['reverse','alt-g','alt-q','consensus','light']:
        a=data[n]
        wins=[i for i,r in a.items() if r['correct'] and not data['gemma'][i]['correct']]
        lost=[i for i,r in a.items() if not r['correct'] and data['gemma'][i]['correct']]
        print(f'- {n} için kazanılanlar {wins}, kaybedilenler {lost}.')
    c=data['consensus']
    print(f'\nEk oy {sum(r["changes"]>0 for r in c.values())} yanıtta toplam {sum(r["changes"] for r in c.values())} token seçimini değiştirdi.')
