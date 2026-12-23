use super::{hidden_state_bridge::Bridge, model_adapter::Adapter, Model};

pub struct Scheduler {
    donor: Model,
    bridge: Bridge,
    gain: f32,
    limited: bool,
}
fn tail(s: &str) -> &str {
    let mut offset = s.len().saturating_sub(192);
    while !s.is_char_boundary(offset) {
        offset += 1;
    }
    &s[offset..]
}
impl Scheduler {
    pub fn new(method: &str, gain: f32) -> Self {
        Self {
            donor: Model::new(if method.contains("reverse-") {
                "qwen"
            } else {
                "gemma"
            }),
            bridge: Bridge::load(method.strip_prefix("bounded-").unwrap_or(method)),
            limited: method.starts_with("bounded-"),
            gain,
        }
    }
    pub fn prefill(&self, q: &Model, input: &[i32], prompt: &str) -> (i32, [f32; 2]) {
        let (last, head) = input.split_last().unwrap();
        q.observe(head, 1, None);
        let mut forward = self.bridge.forward.transfer(&q.read(0), self.gain);
        if self.limited {
            self.bridge.forward.limit(&mut forward);
        }
        let g = &self.donor;
        g.observe(&g.prompt(tail(prompt)), 3, Some((1, &forward)));
        let mut reverse = self.bridge.reverse.transfer(&g.read(1), self.gain);
        if self.limited {
            self.bridge.reverse.limit(&mut reverse);
        }
        let token = q.observe(&[*last], 2, Some((2, &reverse)));
        let norm = |a: &[f32]| a.iter().map(|v| v * v).sum::<f32>().sqrt();
        let ratios = [
            norm(&forward) / norm(&g.read(0)),
            norm(&reverse) / norm(&q.read(1)),
        ];
        q.off();
        g.off();
        (token, ratios)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unicode() {
        let s = "ğaç🐍".repeat(100);
        assert!(s.ends_with(tail(&s)));
        assert!(tail(&s).len() <= 192);
        assert_eq!(tail("😀"), "😀");
    }
}
