use super::{fusion_scheduler::Scheduler, model_adapter::Adapter, Model, Ptr};
extern "C" {
    fn rewind_gemma(r: Ptr, pos: i32) -> bool;
    fn top_gap(r: Ptr) -> f32;
}
fn gate(gap: f32) -> f32 {
    (1. - gap / 1.5).clamp(0., 1.)
}
// Keep only the direction tangent to the recipient state, with a per-query cap.
fn filter(delta: &mut [f32], state: &[f32], cap: f32) {
    assert_eq!(delta.len(), state.len());
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let norm2 = dot(state, state).max(1e-12);
    let parallel = dot(delta, state) / norm2;
    for (d, s) in delta.iter_mut().zip(state) {
        *d -= parallel * s;
    }
    let scale = (cap * (norm2 / dot(delta, delta).max(1e-12)).sqrt()).min(1.);
    for d in delta {
        *d *= scale;
    }
}
impl Scheduler {
    pub fn adaptive(&self, m: &Model, input: &[i32], prompt: &str) -> (i32, [f32; 2]) {
        assert!(m.g);
        if prompt.len() > 192 {
            return (m.decode(input), [0.; 2]);
        }
        let (last, head) = input.split_last().unwrap();
        m.observe(head, 1, None);
        let x = m.read(0);
        let token = m.observe(&[*last], 2, None);
        let strength = gate(unsafe { top_gap(m.p) });
        if strength == 0. || token < 0 {
            m.off();
            return (token, [0.; 2]);
        }
        let base = m.read(1);
        let peer = &self.donor;
        let f = self.bridge.forward.transfer(&x, 0.05);
        peer.observe(&peer.prompt(prompt), 3, Some((1, &f)));
        let mut z = self.bridge.reverse.transfer(&peer.read(1), 0.05 * strength);
        filter(&mut z, &base, 0.015 * strength);
        assert!(unsafe { rewind_gemma(m.p, head.len() as i32) });
        let next = m.observe(&[*last], 2, Some((2, &z)));
        let norm = |x: &[f32]| x.iter().map(|u| u * u).sum::<f32>().sqrt();
        let ratios = [norm(&f) / norm(&peer.read(0)), norm(&z) / norm(&base)];
        m.off();
        peer.off();
        (next, ratios)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn confidence() {
        assert_eq!(gate(0.), 1.);
        assert_eq!(gate(1.5), 0.);
        assert_eq!(gate(0.75), 0.5);
    }
    #[test]
    fn tangent() {
        let mut d = [4., 3.];
        filter(&mut d, &[2., 0.], 0.01);
        assert!(d[0].abs() < 1e-6 && (d[1] - 0.02).abs() < 1e-6);
    }
}
