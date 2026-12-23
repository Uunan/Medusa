use super::memory_bridge::Memory;
use super::{hidden_state_bridge::Bridge, model_adapter::Adapter, Model};

pub struct Scheduler {
    pub(crate) donor: Model,
    pub(crate) bridge: Bridge,
    gain: f32,
    limited: bool,
    memory: Option<Memory>,
    innovation: bool,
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
        let memory = matches!(method, "attention" | "innovation" | "consensus").then(Memory::load);
        let innovation = method != "attention";
        let method = if memory.is_some() {
            "bounded-reverse-ridge"
        } else {
            method
        };
        Self {
            memory,
            innovation,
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
    pub fn vote(&self, m: &Model, t: i32) -> i32 {
        super::consensus::choose(m, &self.donor, t)
    }
    pub fn advance(&self, bytes: &[u8]) -> bool {
        self.donor
            .transcode(bytes)
            .is_some_and(|ids| self.donor.decode(&ids) >= 0)
    }
    pub fn prefill(&self, q: &Model, input: &[i32], prompt: &str) -> (i32, [f32; 2]) {
        let (last, head) = input.split_last().unwrap();
        q.observe(head, 1, None);
        let x = q.read(0);
        let mut forward = match &self.memory {
            Some(mem) => mem.send(&x),
            None => self.bridge.forward.transfer(&x, self.gain),
        };
        if self.limited {
            self.bridge.forward.limit(&mut forward);
            if self.memory.is_some() {
                forward.iter_mut().for_each(|v| *v *= 0.5);
            }
        }
        let g = &self.donor;
        g.observe(&g.prompt(tail(prompt)), 3, Some((1, &forward)));
        let z = g.read(1);
        let mut reverse = match &self.memory {
            Some(mem) => mem.receive(&x, &z, self.innovation),
            None => self.bridge.reverse.transfer(&z, self.gain),
        };
        if self.limited {
            self.bridge.reverse.limit(&mut reverse);
            if self.memory.is_some() {
                reverse.iter_mut().for_each(|v| *v *= 0.5);
            }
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

    /// Identical to prefill, except the donor stops execution right after reading l_out-16
    /// (skipping blocks 17..end and the lm_head projection).
    pub fn prefill_fast(&self, q: &Model, input: &[i32], prompt: &str) -> (i32, [f32; 2]) {
        let (last, head) = input.split_last().unwrap();
        q.observe(head, 1, None);
        let x = q.read(0);
        let mut forward = match &self.memory {
            Some(mem) => mem.send(&x),
            None => self.bridge.forward.transfer(&x, self.gain),
        };
        if self.limited {
            self.bridge.forward.limit(&mut forward);
            if self.memory.is_some() {
                forward.iter_mut().for_each(|v| *v *= 0.5);
            }
        }
        let g = &self.donor;
        let g_tokens = g.prompt(tail(prompt));
        g.watch_names(&["l_out-10", "l_out-16"], Some(1));
        g.add_injection(&super::model_adapter::Injection {
            slot: 0,
            mode: 1,
            vec: &forward,
            reference: None,
            alpha: 1.0,
            cap: 1.0,
        });
        g.decode_silent(&g_tokens);
        let g0 = g.read_slot(0);
        let z = g.read_slot(1);
        let mut reverse = match &self.memory {
            Some(mem) => mem.receive(&x, &z, self.innovation),
            None => self.bridge.reverse.transfer(&z, self.gain),
        };
        if self.limited {
            self.bridge.reverse.limit(&mut reverse);
            if self.memory.is_some() {
                reverse.iter_mut().for_each(|v| *v *= 0.5);
            }
        }
        let token = q.observe(&[*last], 2, Some((2, &reverse)));
        let norm = |a: &[f32]| a.iter().map(|v| v * v).sum::<f32>().sqrt();
        let ratios = [
            norm(&forward) / norm(&g0),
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
