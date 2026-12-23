mod adaptive;
mod alternate;
mod bridge_v2;
mod consensus;
mod fusion_scheduler;
mod hidden_state_bridge;
mod intervention;
mod memory_bridge;
mod model_adapter;
mod prefix_fusion;
mod round_four;
mod router;
mod semantic_router;
mod token_alignment;
use std::{
    ffi::{c_void, CString},
    time::Instant,
};
type Ptr = *mut c_void;
extern "C" {
    fn load_model(s: *const i8) -> Ptr;
    fn release(p: Ptr);
    fn start(p: Ptr, s: *const i8, t: *mut i32) -> i32;
    fn step(p: Ptr, t: *const i32, n: i32) -> i32;
    fn piece(p: Ptr, t: i32, b: *mut u8) -> i32;
}
struct Model {
    p: Ptr,
    g: bool,
}
impl Drop for Model {
    fn drop(&mut self) {
        unsafe { release(self.p) }
    }
}
impl Model {
    fn new(name: &str) -> Self {
        Self {
            p: unsafe {
                load_model(
                    CString::new(format!(".local/{name}.gguf"))
                        .unwrap()
                        .as_ptr(),
                )
            },
            g: name == "gemma",
        }
    }
    fn prompt(&self, q: &str) -> Vec<i32> {
        let s = if self.g {
            format!("<bos><start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>model\n")
        } else {
            format!(
                "<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        };
        let mut t = vec![0; 4096];
        let n = unsafe { start(self.p, CString::new(s).unwrap().as_ptr(), t.as_mut_ptr()) };
        assert!((1..=3800).contains(&n), "{n}");
        t.truncate(n as usize);
        t
    }
    fn decode(&self, t: &[i32]) -> i32 {
        unsafe { step(self.p, t.as_ptr(), t.len() as i32) }
    }
    fn bytes(&self, t: i32) -> Vec<u8> {
        let mut b = vec![0; 1024];
        let n = unsafe { piece(self.p, t, b.as_mut_ptr()) };
        assert!(n >= 0);
        b.truncate(n as usize);
        b
    }
}
fn rss() -> i64 {
    unsafe {
        let mut r = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut r);
        r.ru_maxrss
    }
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let Some(name) = args.get(1) else {
        eprintln!("Usage: medusa MODEL [QUESTION]");
        return;
    };
    if name == "pack-safetensors" {
        let py = if std::path::Path::new(".local/env/bin/python").exists() {
            ".local/env/bin/python"
        } else {
            "python3"
        };
        let mut cmd = std::process::Command::new(py);
        cmd.arg("research/pack_safetensors.py");
        if let Some(first) = args.get(2) {
            if !first.starts_with('-') {
                cmd.arg("--out").arg(first).args(&args[3..]);
            } else {
                cmd.args(&args[2..]);
            }
        }
        let status = cmd
            .status()
            .expect("failed to launch research/pack_safetensors.py");
        if !status.success() {
            std::process::exit(status.code().unwrap_or(1));
        }
        return;
    }
    if round_four::handles(name) {
        round_four::run(name, &args);
        return;
    }
    if name == "verify" {
        intervention::verify();
        return;
    }
    if name == "align" {
        token_alignment::audit(&Model::new("qwen"), &Model::new("gemma"));
        return;
    }
    if name == "collect-reverse" {
        model_adapter::collect(&Model::new("gemma"), &Model::new("qwen"));
        return;
    }
    if name == "collect-layers" {
        model_adapter::collect_layers(&Model::new("gemma"), &Model::new("qwen"));
        return;
    }
    if name == "collect" {
        model_adapter::collect(&Model::new("qwen"), &Model::new("gemma"));
        return;
    }
    let peer = match name.as_str() {
        "alt-g" => Some(Model::new("qwen")),
        "alt-q" => Some(Model::new("gemma")),
        _ => None,
    };
    let config = match name.as_str() {
        "gemma" | "qwen" | "alt-g" | "alt-q" => None,
        "control" => Some(("ridge", 0.)),
        "ridge" | "cca" | "orthogonal" => Some((name.as_str(), 1.)),
        "bounded-cca" | "bounded-ridge" => Some((name.as_str(), 1.)),
        "attention" | "innovation" | "consensus" => Some((name.as_str(), 1.)),
        "reverse-control" => Some(("bounded-reverse-ridge", 0.)),
        "specialist-control" => Some(("bounded-reverse-ridge", 0.)),
        "specialist" | "specialist-fast" => Some(("bounded-reverse-ridge", 0.0125)),
        "adaptive" => Some(("bounded-reverse-ridge", 0.05)),
        "light" => Some(("bounded-reverse-ridge", 0.05)),
        "reverse" => Some(("bounded-reverse-ridge", 1.)),
        "medusa" => Some(("ridge", 2.)),
        _ => panic!("expected gemma, qwen, collect, control, ridge, cca, orthogonal or medusa"),
    };
    let mut m = Model::new(if name == "alt-q" {
        "qwen"
    } else if matches!(
        name.as_str(),
        "alt-g"
            | "reverse"
            | "reverse-control"
            | "light"
            | "adaptive"
            | "specialist"
            | "specialist-fast"
            | "specialist-control"
            | "attention"
            | "innovation"
            | "consensus"
    ) {
        "gemma"
    } else if config.is_some() {
        "qwen"
    } else {
        name
    });
    let mut scheduler = config.map(|(method, gain)| fusion_scheduler::Scheduler::new(method, gain));
    let mut router = matches!(
        name.as_str(),
        "specialist" | "specialist-fast" | "specialist-control"
    )
    .then(router::Router::new);
    let blind = std::env::var("MEDUSA_BLIND").as_deref() == Ok("1");
    let tasks = if blind {
        include_str!("../benchmarks/blind.tsv")
    } else if std::env::var("MEDUSA_FRESH").as_deref() == Ok("1") {
        include_str!("../benchmarks/fresh.tsv")
    } else {
        include_str!("../benchmarks/tasks.tsv")
    };
    for (id, row) in tasks.lines().enumerate() {
        if args.len() == 2 && std::env::var("MEDUSA_PANEL").as_deref() == Ok("1") && id % 6 != 0 {
            continue;
        }
        if args.len() == 2
            && std::env::var("MEDUSA_PROBE").as_deref() == Ok("1")
            && ![6, 25].contains(&id)
        {
            continue;
        }
        let mut it = row.split('\t');
        let cat = it.next().unwrap();
        let key = it.next().unwrap();
        let gold = it.next().unwrap();
        let code = matches!(cat, "code" | "debug" | "algorithm");
        let q = if args.len() > 2 {
            args[2].clone()
        } else if code && blind && id % 2 == 1 {
            format!("Return only a single integer expression using x, y, digits, parentheses, and standard arithmetic operators. No markdown. {key}")
        } else if code {
            format!("Return only a single Rust integer expression using x, y, decimal literals and + - * / % ( ). No markdown. {key}")
        } else if cat == "long" {
            let data = (0..280)
                .step_by(2)
                .map(|i| {
                    let i = i + key.parse::<usize>().unwrap() % 2;
                    format!(
                        "{}={}\n",
                        i,
                        if i.to_string() == key {
                            gold.parse().unwrap()
                        } else {
                            1000 + (i * 7817) % 9000
                        }
                    )
                })
                .collect::<String>();
            format!("{data}Return only the value for key {key}.")
        } else if cat == "tr" {
            format!("Yalnızca kısa yanıtı yaz. {key}")
        } else {
            format!("Give only the short answer without explanation. {key}")
        };
        let begin = Instant::now();
        if let Some(r) = router.as_mut() {
            r.select(&mut m, scheduler.as_mut().unwrap(), &q);
        }
        let input = m.prompt(&q);
        let (mut t, ratios) = match &scheduler {
            Some(s) if name == "adaptive" => s.adaptive(&m, &input, &q),
            Some(s) if name == "specialist-fast" => s.prefill_fast(&m, &input, &q),
            Some(s) => s.prefill(&m, &input, &q),
            None => (m.decode(&input), [0.; 2]),
        };
        let mut voting = name == "consensus" && q.len() <= 192;
        let mut changes = 0;
        if voting {
            let new = scheduler.as_ref().unwrap().vote(&m, t);
            changes += i32::from(t != new);
            t = new;
        }
        let first = begin.elapsed().as_secs_f64();
        let mut turns = peer
            .as_ref()
            .map(|other| alternate::Turns::new(&m, other, &q));
        let mut out = vec![];
        let mut n = 0;
        let limit = if args.len() > 2 { 240 } else { 20 };
        while t >= 0 && n < limit {
            if let Some(turns) = turns.as_mut() {
                n += 1;
                t = turns.emit(t, &mut out, n < limit);
                continue;
            }
            let bytes = m.bytes(t);
            out.extend(&bytes);
            n += 1;
            if n < limit {
                t = m.decode(&[t]);
                if voting && n < 8 && t >= 0 {
                    let s = scheduler.as_ref().unwrap();
                    voting = s.advance(&bytes);
                    if voting {
                        let new = s.vote(&m, t);
                        changes += i32::from(t != new);
                        t = new;
                    }
                }
            }
        }
        let elapsed = begin.elapsed().as_secs_f64();
        let answer = String::from_utf8_lossy(&out);
        if args.len() > 2 {
            println!("{answer}");
            break;
        }
        let score = t != -2 && medusa::grade(code, &answer, gold);
        println!(
            "{}",
            serde_json::json!({"receiver":if m.g{"gemma"}else{"qwen"},"changes":changes,"trace":turns.map(|a|a.trace),"relative_delta":ratios,"id":id,"system":name,"category":cat,"question":q,"gold":gold,"answer":answer,"correct":score,"error":t== -2,"truncated":n==limit,"input":input.len(),"tokens":n,"ttft":first,"seconds":elapsed,"tps":(n-i32::from(n==limit)) as f64/(elapsed-first),"peak_rss":rss()})
        );
    }
}
