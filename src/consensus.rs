//! Use the donor only as evidence for close next-token decisions.
use super::{intervention::logits, Model, Ptr};
extern "C" {
    fn terminal(r: Ptr, id: i32) -> bool;
}
const STOP: usize = 256;
fn key(m: &Model, id: i32) -> usize {
    if unsafe { terminal(m.p, id) } {
        STOP
    } else {
        m.bytes(id)
            .first()
            .copied()
            .map(usize::from)
            .unwrap_or(STOP)
    }
}
fn top(v: &[f32]) -> Vec<usize> {
    let mut ids: Vec<_> = (0..v.len()).collect();
    ids.select_nth_unstable_by(32, |&a, &b| v[b].total_cmp(&v[a]).then(a.cmp(&b)));
    ids.truncate(32);
    ids
}
fn score(logit: f32, mass: f32) -> f32 {
    logit + 0.45 * (mass + 0.02).ln()
}
pub fn choose(m: &Model, peer: &Model, t: i32) -> i32 {
    if t < 0 {
        return t;
    }
    let l = logits(m);
    let best = l[t as usize];
    let candidates = top(&l);
    if !candidates
        .iter()
        .any(|&id| id != t as usize && l[id] >= best - 1.8)
    {
        return t;
    }
    let v = logits(peer);
    let ids = top(&v);
    let max = ids.iter().map(|&i| v[i]).fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.;
    let mut mass = [0f32; 257];
    for i in ids {
        let w = (v[i] - max).exp();
        mass[key(peer, i as i32)] += w;
        total += w;
    }
    let mut pick = t;
    let mut high = score(best, mass[key(m, t)] / total);
    for id in candidates {
        if l[id] < best - 1.8 {
            continue;
        }
        let b = key(m, id as i32);
        if b == STOP {
            continue;
        }
        let s = score(l[id], mass[b] / total);
        if s > high {
            pick = id as i32;
            high = s;
        }
    }
    pick
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn evidence_is_bounded() {
        assert!(score(1., 0.) > score(-1., 1.));
        assert!(score(1., 0.) < score(0.9, 1.));
        let a: Vec<f32> = (0..100).map(|x| x as f32).collect();
        assert!(top(&a).iter().all(|&i| i >= 68));
    }
}
