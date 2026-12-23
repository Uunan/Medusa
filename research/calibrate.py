"""Fit compact frozen residual maps. No training on benchmark questions."""
import json, sys
from pathlib import Path
import numpy as np

def factor(x,y,method):
    mx,my=x.mean(0),y.mean(0)
    a,b=x-mx,y-my
    u,s,v=np.linalg.svd(a,full_matrices=False)
    p,t,w=np.linalg.svd(b,full_matrices=False)
    # Remove the null axis introduced by centering.
    u,s,v=u[:,:-1],s[:-1],v[:-1]
    p,t,w=p[:,:-1],t[:-1],w[:-1]
    lam=s.dot(s)/len(s)*.2
    mu=t.dot(t)/len(t)*.2
    cross=u.T@p
    if method=='ridge':
        m=(s/(s*s+lam))[:,None]*cross*t
    elif method=='orthogonal':
        left,d,right=np.linalg.svd(s[:,None]*cross*t)
        m=(left@right)*(d.sum()/s.dot(s))
    elif method=='cca':
        sx,sy=np.sqrt(s*s+lam),np.sqrt(t*t+mu)
        left,d,right=np.linalg.svd((s/sx)[:,None]*cross*(t/sy))
        k=min(12,len(d))
        m=((left[:,:k]*d[:k])@right[:k])/sx[:,None]*sy
    else:
        raise ValueError(method)
    return mx,v,m@w

def predict(f,x):
    mx,v,w=f
    return (x-mx)@v.T@w

if __name__=='__main__':
    reverse=sys.argv[1:]==["--reverse"]
    prefix="reverse-" if reverse else ""
    samples=[json.loads(l) for l in open(f".local/{prefix}hidden.jsonl")]
    assert len(samples)==40
    data=[np.array(z,dtype=float) for z in zip(*samples)]
    print('# 006 · Ters yön' if reverse else '# 002 · Temsil kalibrasyonu\n')
    print('İlk 32 örnek uyum, son 8 doğrulama için ayrıldı. Ortalama merkezlenmiş kosinüs ve sıfır değişim kestirimine göre kare hata oranı raporlandı. Daha düşük hata daha iyi. Üretim köprüleri sonrasında 40 örneğin tamamıyla kuruldu.\n')
    print('|Yöntem|Yön|Kosinüs|Hata oranı|\n|---|---|---:|---:|')
    for method in ['ridge','orthogonal','cca']:
        maps=[]
        for i,label in [(0,'Q → G'),(2,'G → Q')]:
            x,y=data[i:i+2]
            if reverse: label=label[::-1].replace("←","→")
            f=factor(x[:32],y[:32],method)
            a=predict(f,x[32:])
            b=y[32:]-y[:32].mean(0)
            cos=((a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)).mean()
            print(f'|{method}|{label}|{cos:.4f}|{((a-b)**2).sum()/(b*b).sum():.4f}|')
            mx,v,w=factor(x,y,method)
            maps.append(dict(target_norm=float(np.median(np.linalg.norm(y,axis=1))),mean=mx.tolist(),basis=v.tolist(),output=w.tolist()))
        Path(f'.local/{prefix}{method}.json').write_text(json.dumps(maps,allow_nan=False))
