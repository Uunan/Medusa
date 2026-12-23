"""Match runs by prompt, establish routing-only reference and export measured metrics."""
import csv
import json
from pathlib import Path
from statistics import mean
from collections import Counter

NAMES = ['gemma','qwen','light','adaptive','specialist']

def save(folder,name,rows):
    (folder/f'{name}.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    with (folder/f'{name}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0])
        w.writeheader()
        w.writerows(rows)

def table(folder,n):
    runs={}
    for name in NAMES:
        rows=list(map(json.loads,(folder/f'{name}.jsonl').open()))
        assert [r['id'] for r in rows]==list(range(n))
        assert all(r['system']==name and not r['error'] for r in rows)
        if runs:
            assert all((a['question'],a['gold'])==(b['question'],b['gold']) for a,b in zip(runs['gemma'],rows))
        runs[name]=rows
        if n!=60 or name in ('adaptive','specialist'):
            save(folder,name,rows)
    print('|Profil|Doğru|Başarı|İlk token (sn)|Yanıt (sn)|Adım/sn|RSS (MiB)|Köprü açık|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name,rows in runs.items():
        score=sum(r['correct'] for r in rows)
        rate=sum(r['tokens']-r['truncated'] for r in rows)/sum(r['seconds']-r['ttft'] for r in rows)
        active=sum(all(v>0 for v in r.get('relative_delta',[0,0])) for r in rows)
        print(f'|{name}|{score}/{n}|%{score*100/n:.2f}|{mean(r["ttft"] for r in rows):.3f}|{mean(r["seconds"] for r in rows):.3f}|{rate:.2f}|{max(r["peak_rss"] for r in rows)/2**20:.0f}|{active}|'.replace('.',','))
    print('\n|Alan|'+'|'.join(NAMES)+'|')
    print('|---|'+'---:|'*len(NAMES))
    labels=['Genel bilgi','Mantık','Matematik','Türkçe','İngilizce','Kodlama','Hata ayıklama','Algoritma','Uzun bağlam','Çok aşamalı']
    cats='knowledge logic math tr en code debug algorithm long multi'.split()
    for label,cat in zip(labels,cats):
        count=sum(r['category']==cat for r in rows)
        if count:
            print(f'|{label} (/{count})|'+'|'.join(str(sum(r['correct'] for r in a if r['category']==cat)) for a in runs.values())+'|')
    sp=runs['specialist']
    base=[runs[r['receiver']][i] for i,r in enumerate(sp)]
    diff=[i for i,(r,b) in enumerate(zip(sp,base)) if r['correct']!=b['correct']]
    changed=sum(r['answer']!=b['answer'] for r,b in zip(sp,base))
    decisions=Counter(r['receiver'] for r in sp)
    print(f'\nSpecialist, {decisions["gemma"]} soruda Gemma’yı, {decisions["qwen"]} soruda Qwen’i çıktı modeli olarak seçti. Aynı seçimlerle tek model kayıtlarından hesaplanan köprüsüz referans {sum(r["correct"] for r in base)}/{n}. Ham yanıtı değişen soru sayısı {changed}. Doğruluk sonucu değişen soru numaraları {diff}.')
    print()
    records=[]
    for i,r in enumerate(sp):
        d={k:r[k] for k in ['id','category','question','gold','receiver']}
        d['routing_only_correct']=base[i]['correct']
        for name,rs in runs.items():
            d[name+'_answer']=rs[i]['answer']
            d[name+'_correct']=rs[i]['correct']
        records.append(d)
    save(folder,'light_comparison',records)
    for name in ('adaptive','specialist'):
        a=runs[name]
        wins=[i for i,r in enumerate(a) if r['correct'] and not runs['light'][i]['correct']]
        losses=[i for i,r in enumerate(a) if not r['correct'] and runs['light'][i]['correct']]
        novel=[i for i,r in enumerate(a) if r['correct'] and not any(runs[b][i]['correct'] for b in ('gemma','qwen'))]
        print(f'- {name} için Light’a göre kazanılanlar {wins}, kaybedilenler {losses}. İki tek modelin de kaçırdığı yeni doğrular {novel}.')

if __name__=='__main__':
    print('## 60 soruluk geliştirme testi\n')
    table(Path('reports'),60)
    print('\n## 27 yeni kısa soru\n')
    table(Path('reports/fresh'),27)
    folder=Path('reports/fresh')
    a,b=[list(map(json.loads,(folder/f'{n}.jsonl').open())) for n in ('specialist','specialist-control')]
    assert len(a)==len(b)==27
    for x,y in zip(a,b):
        assert all(x[k]==y[k] for k in ('id','question','gold','receiver'))
        assert not y['error'] and y['relative_delta']==[0,0]
    save(folder,'specialist-control',b)
    changes=[x['id'] for x,y in zip(a,b) if x['correct']!=y['correct']]
    print('\n## Aynı hesap akışında sıfır aktarım\n')
    print(f'Model seçimi ve iki adımlı istem işleme korundu, iki gizli durum güncellemesi sıfırlandı. Kontrol {sum(y["correct"] for y in b)}/27 doğru verdi. Specialist ile doğruluğu farklı soru numaraları {changes}.')
