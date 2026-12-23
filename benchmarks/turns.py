"""Audit observed alternating emissions. Stops are decisions, never displayed tokens."""
import json
from pathlib import Path
from statistics import mean

def read(name):
    rows=list(map(json.loads,Path(f'reports/{name}.jsonl').open()))
    assert [r['id'] for r in rows]==list(range(60))
    return rows

g,q=read('gemma'),read('qwen')
def analyze(name):
    rows=read(name)
    order='GQ' if name=='alt-g' else 'QG'
    base=g if order=='GQ' else q
    for r,b in zip(rows,base):
        assert r['question']==b['question'] and r['gold']==b['gold']
        assert r['tokens']==len(r['trace'])
        assert all(t[0]==order[i%2] for i,t in enumerate(r['trace']))
        assert sum(t[2] for t in r['trace'])==len(r['answer'].encode())
        assert r['relative_delta']==[0,0]
    counts=[sum(t[0]==key for r in rows for t in r['trace']) for key in 'GQ']
    won=[r['id'] for r,b in zip(rows,base) if r['correct'] and not b['correct']]
    lost=[r['id'] for r,b in zip(rows,base) if not r['correct'] and b['correct']]
    novel=[r['id'] for r,a,b in zip(rows,g,q) if r['correct'] and not (a['correct'] or b['correct'])]
    print(f'\n### {name}\n')
    print(f"Gemma {counts[0]}, Qwen {counts[1]} görünür token üretti. {sum(r['tokens']>=2 for r in rows)} yanıtta ikisi de en az bir parça yazdı. {sum(r['error'] for r in rows)} aktarım veya çıkarım hatası kaydedildi.\n")
    print(f"Başlayan modelin tek başına verdiği yanıta göre kazanılan soru ID’leri {won}, kaybedilenler {lost}. İki temel modelin de kaçırdığı yeni doğrular {novel}.\n")
    for long,label in [(False,'Kısa'),(True,'Uzun')]:
        a=[r for r in rows if (r['category']=='long')==long]
        print(f'{label} istemlerde ortalama ilk token {mean(r["ttft"] for r in a):.2f} sn, toplam yanıt {mean(r["seconds"] for r in a):.2f} sn.\n')
    return rows

if __name__=='__main__':
    print('## Token sırası denetimi')
    a,b=analyze('alt-g'),analyze('alt-q')
    print(f"Başlangıç sırası değiştiğinde {sum(x['correct']!=y['correct'] for x,y in zip(a,b))} sorunun doğruluk sonucu değişti.")
