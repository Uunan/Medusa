//! Repeat one prefill while independently switching each causal edge.
use super::{hidden_state_bridge::Bridge, model_adapter::Adapter, Model, Ptr};
extern "C" {
    fn logits_copy(p: Ptr, out: *mut f32, cap: i32) -> i32;
}
pub fn logits(q: &Model) -> Vec<f32> {
    let mut v = vec![0.; 300000];
    let n = unsafe { logits_copy(q.p, v.as_mut_ptr(), v.len() as i32) };
    assert!(n > 0);
    v.truncate(n as usize);
    assert!(v.iter().all(|x| x.is_finite()));
    v
}
fn relative(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let d = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(x - y).powi(2))
        .sum::<f64>();
    (d / a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>()).sqrt()
}
pub fn verify() {
    let q = Model::new("qwen");
    let g = Model::new("gemma");
    let b = Bridge::load("cca");
    for prompt in [
        "Write a word about the sea.",
        "Yedi artı beş kaç eder?",
        "What does a compiler do?",
    ] {
        let run = |forward: bool, reverse: bool| {
            let t = q.prompt(prompt);
            let (last, head) = t.split_last().unwrap();
            q.observe(head, 1, None);
            let mut f = b
                .forward
                .transfer(&q.read(0), if forward { 1. } else { 0. });
            b.forward.limit(&mut f);
            g.observe(&g.prompt(prompt), 3, Some((1, &f)));
            let z = g.read(1);
            let mut r = b.reverse.transfer(&z, if reverse { 1. } else { 0. });
            b.reverse.limit(&mut r);
            q.observe(&[*last], 2, Some((2, &r)));
            (z, logits(&q))
        };
        let (g0, q0) = run(false, false);
        let (g1, blocked) = run(true, false);
        let (_, one) = run(false, true);
        let (_, both) = run(true, true);
        println!(
            "{}",
            serde_json::json!({"prompt":prompt,"gemma16_change":relative(&g0,&g1),"qwen_blocked_change":relative(&q0,&blocked),"qwen_reverse_change":relative(&q0,&one),"qwen_roundtrip_change":relative(&one,&both)})
        );
    }
}
