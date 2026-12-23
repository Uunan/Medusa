//! Independent round-robin decoding. No residual maps or shared vocabulary.
use super::{Model, Ptr};
extern "C" {
    fn encode_piece(r: Ptr, s: *const u8, n: i32, out: *mut i32, cap: i32) -> i32;
}
impl Model {
    pub fn transcode(&self, bytes: &[u8]) -> Option<Vec<i32>> {
        let mut ids = vec![0; 1024];
        let n = unsafe {
            encode_piece(
                self.p,
                bytes.as_ptr(),
                bytes.len() as i32,
                ids.as_mut_ptr(),
                1024,
            )
        };
        if n <= 0 {
            return None;
        }
        ids.truncate(n as usize);
        let roundtrip: Vec<u8> = ids.iter().flat_map(|&id| self.bytes(id)).collect();
        (roundtrip == bytes).then_some(ids)
    }
}
pub struct Turns<'a> {
    models: [&'a Model; 2],
    pending: [Vec<i32>; 2],
    active: usize,
    pub trace: Vec<(char, i32, usize)>,
}
impl<'a> Turns<'a> {
    pub fn new(first: &'a Model, second: &'a Model, prompt: &str) -> Self {
        Self {
            models: [first, second],
            pending: [vec![], second.prompt(prompt)],
            active: 0,
            trace: vec![],
        }
    }
    pub fn emit(&mut self, t: i32, out: &mut Vec<u8>, more: bool) -> i32 {
        let i = self.active;
        let j = 1 - i;
        let m = self.models[i];
        let b = m.bytes(t);
        out.extend(&b);
        self.trace.push((if m.g { 'G' } else { 'Q' }, t, b.len()));
        if !more {
            return t;
        }
        let Some(ids) = self.models[j].transcode(&b) else {
            return -2;
        };
        self.pending[i].push(t);
        self.pending[j].extend(ids);
        self.active = j;
        self.models[j].decode(&std::mem::take(&mut self.pending[j]))
    }
}
