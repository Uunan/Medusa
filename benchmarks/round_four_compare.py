"""Compare Round 4 profiles against single models, Specialist reference, zero-transfer controls,
and norm-matched mismatched-donor controls, with format-vs-reasoning failure diagnostics.
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

CATS = "knowledge logic math tr en code debug algorithm long multi".split()
LABELS = [
    "Genel bilgi",
    "Mantık",
    "Matematik",
    "Türkçe",
    "İngilizce",
    "Kodlama",
    "Hata ayıklama",
    "Algoritma",
    "Uzun bağlam",
    "Çok aşamalı",
]


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.open() if line.strip()]


def is_format_only_miss(row):
    """Heuristic diagnostic: answer failed strict grade, yet contains the exact gold answer
    wrapped in prose, units, assignment (`x = ...`), or markdown.
    """
    if row["correct"]:
        return False
    ans = row["answer"].strip()
    cat = row["category"]
    gold = row["gold"]
    if cat in ("code", "debug", "algorithm"):
        # e.g. `x = (x + y) % 24` or ```rust\n...\n```
        cleaned = re.sub(r"```[a-zA-Z]*", "", ans).replace("`", "").strip()
        if "=" in cleaned:
            rhs = cleaned.split("=", 1)[1].strip()
            if rhs.replace(" ", "") == gold.replace(" ", ""):
                return True
        return cleaned.replace(" ", "") == gold.replace(" ", "")
    al = ans.lower()
    for alt in gold.split("|"):
        pat = r"(?:^|[^a-z0-9çğıöşü])" + re.escape(alt.lower()) + r"(?:$|[^a-z0-9çğıöşü])"
        if re.search(pat, al):
            return True
    return False


def summarize_run(name, rows):
    n = len(rows)
    score = sum(r["correct"] for r in rows)
    ttft = mean(r["ttft"] for r in rows)
    secs = mean(r["seconds"] for r in rows)
    dt = sum(max(r["seconds"] - r["ttft"], 0.0) for r in rows)
    toks = sum(r["tokens"] - int(r["truncated"]) for r in rows)
    tps = toks / dt if dt > 0 else 0.0
    rss = max(r["peak_rss"] for r in rows) / (2**20)
    d0 = [r.get("relative_delta", [0.0, 0.0])[0] for r in rows]
    d1 = [r.get("relative_delta", [0.0, 0.0])[1] for r in rows]
    active = sum(a > 0.0 or b > 0.0 for a, b in zip(d0, d1))
    changes = sum(r.get("changes", 0) for r in rows)
    fmt_miss = sum(is_format_only_miss(r) for r in rows)
    reason_miss = (n - score) - fmt_miss
    return dict(
        name=name,
        n=n,
        score=score,
        pct=score * 100.0 / n,
        ttft=ttft,
        secs=secs,
        tps=tps,
        rss=rss,
        active=active,
        med_d0=median(d0),
        med_d1=median(d1),
        changes=changes,
        fmt_miss=fmt_miss,
        reason_miss=reason_miss,
    )


def compare_folder(folder: Path, names: list[str], export_csv: Path | None = None):
    runs = {}
    for name in names:
        p = folder / f"{name}.jsonl"
        if not p.exists():
            continue
        rows = load_jsonl(p)
        if runs:
            ref = next(iter(runs.values()))
            assert len(rows) == len(ref), f"length mismatch: {name} ({len(rows)}) vs {len(ref)}"
            assert all(
                (a["id"], a["question"], a["gold"]) == (b["id"], b["question"], b["gold"])
                for a, b in zip(ref, rows)
            ), f"prompt/gold mismatch in {name}"
        runs[name] = rows

    if not runs:
        print(f"No runs found in {folder}")
        return

    n = len(next(iter(runs.values())))
    print(f"### {folder} (N={n})\n")
    print("|Profil|Doğru|Başarı|İlk token (sn)|Yanıt (sn)|Adım/sn|RSS (MiB)|Medyan Δ (fwd/rev)|Değiş|Biçim/Muhakeme Hata|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, rows in runs.items():
        s = summarize_run(name, rows)
        print(
            f"|{name}|{s['score']}/{n}|%{s['pct']:.2f}|{s['ttft']:.3f}|{s['secs']:.3f}|{s['tps']:.2f}|{s['rss']:.0f}|{s['med_d0']:.4f}/{s['med_d1']:.4f}|{s['changes']}|{s['fmt_miss']}/{s['reason_miss']}|"
        )

    print("\n|Alan|" + "|".join(runs.keys()) + "|")
    print("|---|" + "---:|" * len(runs))
    first_rows = next(iter(runs.values()))
    for label, cat in zip(LABELS, CATS):
        cnt = sum(r["category"] == cat for r in first_rows)
        if cnt:
            vals = [str(sum(r["correct"] for r in rs if r["category"] == cat)) for rs in runs.values()]
            print(f"|{label} (/{cnt})|" + "|".join(vals) + "|")

    g = runs.get("gemma")
    q = runs.get("qwen")
    if g and q:
        both = [i for i in range(n) if g[i]["correct"] and q[i]["correct"]]
        only_g = [i for i in range(n) if g[i]["correct"] and not q[i]["correct"]]
        only_q = [i for i in range(n) if not g[i]["correct"] and q[i]["correct"]]
        neither = [i for i in range(n) if not g[i]["correct"] and not q[i]["correct"]]
        print(
            f"\nTek model ayrışımı: ortak doğru={len(both)}, yalnız Gemma={len(only_g)} {only_g}, "
            f"yalnız Qwen={len(only_q)} {only_q}, ortak yanlış={len(neither)}, birlik üst sınırı={len(both)+len(only_g)+len(only_q)}/{n}."
        )

    print("\n#### Eşleştirilmiş Kontroller ve Kazanım/Kayıp Soru Numaraları")
    for name, rows in runs.items():
        if name in ("gemma", "qwen") or name.endswith("-control") or name.endswith("-mismatch"):
            continue
        lines = []
        rec_counts = Counter(r.get("receiver", "qwen" if name == "qwen" else "gemma") for r in rows)
        lines.append(f"alıcı={dict(rec_counts)}")
        if g and q:
            routed_base = [
                runs[r.get("receiver", "qwen" if name == "qwen" else "gemma")][i]
                for i, r in enumerate(rows)
            ]
            routed_score = sum(b["correct"] for b in routed_base)
            w_r = [i for i, (a, b) in enumerate(zip(rows, routed_base)) if a["correct"] and not b["correct"]]
            l_r = [i for i, (a, b) in enumerate(zip(rows, routed_base)) if not a["correct"] and b["correct"]]
            novel = [i for i, a in enumerate(rows) if a["correct"] and not g[i]["correct"] and not q[i]["correct"]]
            lines.append(f"köprüsüz-ref={routed_score}/{n} (+{w_r} / -{l_r})")
            if novel:
                lines.append(f"İKİ MODELİN KAÇIRDIĞI YENİ DOĞRULAR={novel}")
        ctrl = runs.get(f"{name}-control")
        if ctrl:
            wc = [i for i, (a, b) in enumerate(zip(rows, ctrl)) if a["correct"] and not b["correct"]]
            lc = [i for i, (a, b) in enumerate(zip(rows, ctrl)) if not a["correct"] and b["correct"]]
            lines.append(f"vs zero-control ({sum(b['correct'] for b in ctrl)}/{n}): +{wc} / -{lc}")
        mm = runs.get(f"{name}-mismatch")
        if mm:
            wm = [i for i, (a, b) in enumerate(zip(rows, mm)) if a["correct"] and not b["correct"]]
            lm = [i for i, (a, b) in enumerate(zip(rows, mm)) if not a["correct"] and b["correct"]]
            lines.append(f"vs mismatch-control ({sum(b['correct'] for b in mm)}/{n}): +{wm} / -{lm}")
        print(f"- **{name}**: " + " | ".join(lines))

    if export_csv is not None:
        records = []
        for i in range(n):
            rec = {
                "id": first_rows[i]["id"],
                "category": first_rows[i]["category"],
                "question": first_rows[i]["question"],
                "gold": first_rows[i]["gold"],
            }
            for name, rs in runs.items():
                rec[f"{name}_rec"] = rs[i].get("receiver", "qwen" if name == "qwen" else "gemma")
                rec[f"{name}_ans"] = rs[i]["answer"].replace("\n", "\\n")
                rec[f"{name}_ok"] = rs[i]["correct"]
            records.append(rec)
        with export_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, records[0].keys())
            w.writeheader()
            w.writerows(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()
    compare_folder(args.folder, args.names, args.csv)


if __name__ == "__main__":
    main()
