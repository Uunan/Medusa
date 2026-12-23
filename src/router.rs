//! Selection uses only prompt text, never benchmark labels.
use super::{fusion_scheduler::Scheduler, hidden_state_bridge::Bridge, Model};
pub fn technical(prompt: &str) -> bool {
    let s = prompt.to_lowercase();
    let keyword = s.split(|c: char| !c.is_alphanumeric()).any(|w| {
        matches!(
            w,
            "rust"
                | "python"
                | "javascript"
                | "sql"
                | "code"
                | "kod"
                | "kodu"
                | "kodla"
                | "function"
                | "fonksiyon"
                | "debug"
                | "compiler"
                | "algorithm"
                | "algoritma"
                | "gcd"
                | "lcm"
                | "mod"
                | "modulo"
                | "equation"
                | "denklem"
                | "ebob"
                | "ekok"
                | "calculate"
                | "hesapla"
                | "integral"
                | "derivative"
                | "türev"
        )
    });
    keyword
        || s.contains("->")
        || s.chars().filter(|c| c.is_ascii_digit()).count() >= 2
            && s.contains(['+', '*', '/', '×', '÷', '^'])
}
pub struct Router {
    other: Bridge,
}
impl Router {
    pub fn new() -> Self {
        Self {
            other: Bridge::load("ridge"),
        }
    }
    pub fn select(&mut self, model: &mut Model, s: &mut Scheduler, prompt: &str) {
        if model.g == technical(prompt) {
            std::mem::swap(model, &mut s.donor);
            std::mem::swap(&mut s.bridge, &mut self.other);
        }
        debug_assert_ne!(model.g, s.donor.g);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn multilingual() {
        for p in ["Rust ile yaz", "EBOB hesapla", "12*3", "Python function"] {
            assert!(technical(p));
        }
        for p in ["Who wrote Hamlet?", "42 yaşında", "işlevsel kodlama nedir?"] {
            assert!(!technical(p));
        }
    }
}
