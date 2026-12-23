use medusa::grade;
#[test]
fn arithmetic() {
    assert!(grade(true, "x*(x-1)/2", "(x*x-x)/2"));
    for s in [
        "x/0",
        "x+y*2",
        "x;panic!()",
        "x+",
        "99999999999999999999999",
    ] {
        assert!(!grade(true, s, "(x+y)*2"));
    }
}
#[test]
fn exact() {
    assert!(grade(false, "Pacific.", "ocean|pacific"));
    assert!(!grade(false, "not 7", "7"));
}
#[test]
fn coverage() {
    let mut counts = std::collections::HashMap::new();
    for line in include_str!("../benchmarks/tasks.tsv").lines() {
        let v: Vec<_> = line.split('\t').collect();
        assert_eq!(v.len(), 3);
        *counts.entry(v[0]).or_insert(0) += 1;
    }
    assert_eq!(counts.len(), 10);
    assert!(counts.values().all(|&v| v == 6));
}
