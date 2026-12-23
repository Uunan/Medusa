//! Compare decoded byte boundaries, independent of either vocabulary's IDs.
use super::{start, CString, Model};
use std::collections::BTreeSet;

fn boundaries(m: &Model, s: &str) -> BTreeSet<usize> {
    let mut tokens = vec![0; 4096];
    let n = unsafe { start(m.p, CString::new(s).unwrap().as_ptr(), tokens.as_mut_ptr()) };
    assert!(n > 0);
    let mut bytes = Vec::new();
    let mut ends = BTreeSet::new();
    for &t in &tokens[..n as usize] {
        bytes.extend(m.bytes(t));
        if s.is_char_boundary(bytes.len()) {
            ends.insert(bytes.len());
        }
    }
    assert_eq!(bytes, s.as_bytes(), "non-round-tripping tokenizer");
    ends
}
pub fn audit(q: &Model, g: &Model) {
    for s in include_str!("../benchmarks/anchors.txt")
        .lines()
        .chain(["İstanbul'da çığ 🌍", "let toplam = 42_000;"])
    {
        let a = boundaries(q, s);
        let b = boundaries(g, s);
        println!(
            "{}",
            serde_json::json!({"text":s,"qwen":a,"gemma":b,"shared":a.intersection(&b).collect::<Vec<_>>() })
        );
    }
}
