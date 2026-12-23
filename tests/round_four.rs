use std::collections::{HashMap, HashSet};

#[test]
fn blind_set_is_isolated_and_balanced() {
    let old: HashSet<String> = include_str!("../benchmarks/tasks.tsv")
        .lines()
        .chain(include_str!("../benchmarks/fresh.tsv").lines())
        .map(|l| l.split('\t').nth(1).unwrap().to_lowercase())
        .collect();
    let anchors: Vec<String> = include_str!("../benchmarks/anchors.txt")
        .lines()
        .map(|l| l.to_lowercase())
        .chain(
            include_str!("../benchmarks/anchors_v2.tsv")
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| l.split('\t').nth(1).unwrap().to_lowercase()),
        )
        .collect();
    let mut seen = HashSet::new();
    let mut counts = HashMap::new();
    for row in include_str!("../benchmarks/blind.tsv").lines() {
        let cols: Vec<_> = row.split('\t').collect();
        assert_eq!(cols.len(), 3);
        let key_lc = cols[1].to_lowercase();
        assert!(seen.insert(key_lc.clone()), "duplicate blind key: {key_lc}");
        assert!(!old.contains(&key_lc), "overlap with old sets: {key_lc}");
        if cols[0] != "long" {
            for a in &anchors {
                assert!(
                    !a.contains(&key_lc),
                    "blind key {key_lc:?} leaked into anchor {a:?}"
                );
            }
        }
        *counts.entry(cols[0]).or_insert(0) += 1;
        if matches!(cols[0], "code" | "debug" | "algorithm") {
            assert!(
                medusa::grade(true, cols[2], cols[2]),
                "invalid gold expr: {}",
                cols[2]
            );
        }
    }
    assert_eq!(counts.len(), 10);
    assert!(counts.values().all(|&n| n == 6));
}

#[test]
fn anchors_v2_is_stratified_and_clean() {
    let mut seen = HashSet::new();
    let mut counts = HashMap::new();
    let bench_keys: Vec<String> = include_str!("../benchmarks/tasks.tsv")
        .lines()
        .chain(include_str!("../benchmarks/fresh.tsv").lines())
        .chain(include_str!("../benchmarks/blind.tsv").lines())
        .filter_map(|l| {
            let mut it = l.split('\t');
            let cat = it.next()?;
            let key = it.next()?;
            (cat != "long").then(|| key.to_lowercase())
        })
        .collect();
    for (idx, line) in include_str!("../benchmarks/anchors_v2.tsv")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
    {
        let cols: Vec<_> = line.split('\t').collect();
        assert_eq!(cols.len(), 2, "bad line {idx}: {line}");
        let p = cols[1].to_lowercase();
        assert!(seen.insert(p.clone()), "duplicate anchor_v2: {p}");
        for k in &bench_keys {
            assert!(!p.contains(k), "benchmark key {k:?} leaked in anchor {p:?}");
        }
        *counts.entry(cols[0]).or_insert(0) += 1;
    }
    assert_eq!(counts.len(), 10);
    assert!(counts.values().all(|&n| n == 62));
}
