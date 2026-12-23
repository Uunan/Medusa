use std::collections::{HashMap, HashSet};

#[test]
fn fresh_set_is_separate_and_balanced() {
    let old: HashSet<_> = include_str!("../benchmarks/tasks.tsv")
        .lines()
        .map(|line| line.split('\t').nth(1).unwrap())
        .collect();
    let mut seen = HashSet::new();
    let mut counts = HashMap::new();
    for row in include_str!("../benchmarks/fresh.tsv").lines() {
        let cols: Vec<_> = row.split('\t').collect();
        assert_eq!(cols.len(), 3);
        assert!(seen.insert(cols[1]) && !old.contains(cols[1]));
        *counts.entry(cols[0]).or_insert(0) += 1;
        if matches!(cols[0], "code" | "debug" | "algorithm") {
            assert!(medusa::grade(true, cols[2], cols[2]));
        }
    }
    assert_eq!(counts.len(), 9);
    assert!(counts.values().all(|&n| n == 3));
}
