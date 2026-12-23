"""Summarize complete Rust runs. Only uses the Python standard library."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

root = Path("reports")
runs = {}
for name in sys.argv[1:]:
    rows = list(map(json.loads, (root / f"{name}.jsonl").read_text().splitlines()))
    assert [r["id"] for r in rows] == list(range(60))
    if runs:
        assert all((a["question"], a["gold"]) == (b["question"], b["gold"])
                   for a,b in zip(next(iter(runs.values())),rows))
    runs[name] = rows
    with (root / f"{name}.json").open("w") as f:
        json.dump(rows,f,ensure_ascii=False,indent=1)
    with (root / f"{name}.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)

print("# Medusa ölçümleri\n")
print("Apple M1, 8 GiB, Metal, Q4_K_M. Her sistem ayrı süreçte çalıştı. Model yüklemesi hariç, ilk sorgu dahil. Süreler saniye. İlk token süresine şablon ve tokenizasyon dahil. Üretim hızı ilk token sonrası adımların toplam süreye bölümü, varsa durdurma adımı dahil. RSS süreç tepe değeridir, Metal bellek tahsisini ayrı ölçmez.\n")
print("|Sistem|Doğru|Başarı|İlk token ort.|Token/sn|Yanıt ort.|RSS MiB|Çıkarım hatası|Sınıra ulaştı|")
print("|---|"+"---:|"*8)
for name,rs in runs.items():
    n = sum(r["correct"] for r in rs)
    rate = sum(r["tokens"]-r["truncated"] for r in rs)/sum(r["seconds"]-r["ttft"] for r in rs)
    print(f'|{name}|{n}/60|{n/60:.1%}|{mean(r["ttft"] for r in rs):.3f}|{rate:.2f}|{mean(r["seconds"] for r in rs):.3f}|{max(r["peak_rss"] for r in rs)/2**20:.0f}|{mean(r["error"] for r in rs):.1%}|{sum(r["truncated"] for r in rs)}|')
print("\n|Alan (6 soru)|"+"|".join(runs)+"|")
print("|---|"+"---:|"*len(runs))
for cat in dict.fromkeys(r["category"] for r in rs):
    print("|"+cat+"|"+"|".join(str(sum(r["correct"] for r in rows if r["category"]==cat)) for rows in runs.values())+"|")
print("\nHer soru eşit ağırlıklı. Açgözlü seçim, 20 token sınırı, Qwen düşünme modu kapalı. Kod, hata ayıklama ve algoritma puanları 416 pozitif girdi çifti üzerinde tamsayı ifadesi eşdeğerliğini ölçer. Diğer yanıtlar kısa referanslarla karşılaştırılır. Uzun bağlam testi 140 kayıt içinde anahtar arar. Bu testler kapsamlı yazılım üretimini, serbest anlatımı veya tam bağlam sınırını ölçmez. Öznel puan verilmedi.")
for name,rows in list(runs.items())[2:]:
    g,q = list(runs.values())[:2]
    def ids(fn):
        return [a['id'] for a,b,c in zip(rows,g,q) if fn(a['correct'],b['correct'],c['correct'])]
    print(f"\n## {name}\n\nİki temel modelin de kaçırdığı yeni doğrular {ids(lambda a,b,c:a and not(b or c))}. Qwen karşısında kazanılanlar {ids(lambda a,b,c:a and not c)}, kaybedilenler {ids(lambda a,b,c:c and not a)}.")
