use super::{Model, Ptr};
use std::ffi::CString;
use std::fs::File;
use std::io::{BufWriter, Write};

extern "C" {
    fn watch(p: Ptr, mask: i32, inject: i32, d: *const f32, dim: i32);
    fn state(p: Ptr, i: i32) -> *const f32;
    fn watch_clear(p: Ptr);
    fn watch_add(p: Ptr, name: *const i8) -> i32;
    fn watch_early_stop(p: Ptr, slot: i32);
    fn watch_inject(
        p: Ptr,
        slot: i32,
        mode: i32,
        vec: *const f32,
        r: *const f32,
        dim: i32,
        alpha: f32,
        cap: f32,
    ) -> i32;
    fn state_slot(p: Ptr, slot: i32) -> *const f32;
    fn applied_rel(p: Ptr, idx: i32) -> f32;
    fn decode_only(p: Ptr, t: *const i32, n: i32) -> i32;
    fn top_probs(
        p: Ptr,
        k: i32,
        out_ids: *mut i32,
        out_probs: *mut f32,
        out_entropy: *mut f32,
        out_gap: *mut f32,
    ) -> i32;
}

pub trait Adapter {
    fn width(&self) -> usize;
    fn observe(&self, tokens: &[i32], mask: i32, inject: Option<(i32, &[f32])>) -> i32;
    fn read(&self, layer: i32) -> Vec<f32>;
}

impl Adapter for Model {
    fn width(&self) -> usize {
        if self.g {
            2304
        } else {
            2048
        }
    }
    fn observe(&self, tokens: &[i32], mask: i32, inject: Option<(i32, &[f32])>) -> i32 {
        let (layer, d) = inject.unwrap_or((0, &[]));
        if layer != 0 {
            assert_eq!(d.len(), self.width());
            assert!(d.iter().all(|x| x.is_finite()));
            assert!(tokens.len() <= 512);
        }
        unsafe { watch(self.p, mask, layer, d.as_ptr(), self.width() as i32) };
        let t = self.decode(tokens);
        assert_ne!(t, -2);
        t
    }
    fn read(&self, layer: i32) -> Vec<f32> {
        assert!((0..2).contains(&layer));
        unsafe {
            let p = state(self.p, layer);
            assert!(!p.is_null(), "missing residual node {layer}");
            std::slice::from_raw_parts(p, self.width()).to_vec()
        }
    }
}

#[allow(dead_code)]
pub struct Injection<'a> {
    pub slot: i32,
    pub mode: i32,
    pub vec: &'a [f32],
    pub reference: Option<&'a [f32]>,
    pub alpha: f32,
    pub cap: f32,
}

#[allow(dead_code)]
impl Model {
    pub fn off(&self) {
        unsafe { watch_clear(self.p) }
    }
    pub fn watch_names(&self, names: &[&str], early_stop: Option<i32>) {
        unsafe {
            watch_clear(self.p);
            for &name in names {
                let c = CString::new(name).unwrap();
                watch_add(self.p, c.as_ptr());
            }
            if let Some(slot) = early_stop {
                watch_early_stop(self.p, slot);
            }
        }
    }
    pub fn add_injection(&self, inj: &Injection<'_>) -> i32 {
        assert_eq!(inj.vec.len(), self.width());
        assert!(inj.vec.iter().all(|x| x.is_finite()));
        let ref_ptr = match inj.reference {
            Some(r) => {
                assert_eq!(r.len(), self.width());
                assert!(r.iter().all(|x| x.is_finite()));
                r.as_ptr()
            }
            None => std::ptr::null(),
        };
        unsafe {
            watch_inject(
                self.p,
                inj.slot,
                inj.mode,
                inj.vec.as_ptr(),
                ref_ptr,
                self.width() as i32,
                inj.alpha,
                inj.cap,
            )
        }
    }
    pub fn decode_silent(&self, tokens: &[i32]) {
        assert!(tokens.len() <= 512);
        let rc = unsafe { decode_only(self.p, tokens.as_ptr(), tokens.len() as i32) };
        assert_ne!(rc, -2);
    }
    pub fn read_slot(&self, slot: i32) -> Vec<f32> {
        unsafe {
            let p = state_slot(self.p, slot);
            assert!(!p.is_null(), "missing watched slot {slot}");
            std::slice::from_raw_parts(p, self.width()).to_vec()
        }
    }
    pub fn injection_rel(&self, idx: i32) -> f32 {
        unsafe { applied_rel(self.p, idx) }
    }
    pub fn top_distribution(&self, k: usize) -> (Vec<(i32, f32)>, f32, f32) {
        let k = k.min(128);
        let mut ids = vec![0i32; k];
        let mut probs = vec![0f32; k];
        let mut ent = 0f32;
        let mut gap = 0f32;
        let m = unsafe {
            top_probs(
                self.p,
                k as i32,
                ids.as_mut_ptr(),
                probs.as_mut_ptr(),
                &mut ent,
                &mut gap,
            )
        };
        assert!(m > 0);
        let pairs = ids[..m as usize]
            .iter()
            .copied()
            .zip(probs[..m as usize].iter().copied())
            .collect();
        (pairs, ent, gap)
    }
}

pub fn collect(q: &Model, g: &Model) {
    for prompt in include_str!("../benchmarks/anchors.txt").lines() {
        let input = q.prompt(prompt);
        let (last, head) = input.split_last().unwrap();
        q.observe(head, 1, None);
        let x = q.read(0);
        g.observe(&g.prompt(prompt), 3, None);
        let y = g.read(0);
        let z = g.read(1);
        q.observe(&[*last], 2, None);
        let w = q.read(1);
        println!("{}", serde_json::json!([x, y, z, w]));
    }
}

pub const GEMMA_HEAD_LAYERS: &[&str] = &["l_out-6", "l_out-10", "l_out-14", "l_out-16"];
pub const GEMMA_LAST_LAYERS: &[&str] = &[
    "l_out-6",
    "l_out-10",
    "l_out-14",
    "l_out-16",
    "l_out-19",
    "l_out-22",
    "l_out-24",
    "l_out-25",
    "result_norm",
];
pub const QWEN_HEAD_LAYERS: &[&str] = &["l_out-7", "l_out-10", "l_out-11", "l_out-15", "l_out-16"];
pub const QWEN_LAST_LAYERS: &[&str] = &[
    "l_out-7",
    "l_out-10",
    "l_out-11",
    "l_out-15",
    "l_out-16",
    "l_out-19",
    "l_out-21",
    "l_out-23",
    "result_norm",
];

fn write_f32s(w: &mut BufWriter<File>, v: &[f32]) {
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    w.write_all(bytes).unwrap();
}

/// Collect multi-layer hidden states and logit calibration stats across benchmarks/anchors_v2.tsv.
/// Outputs compact binary float32 vectors to .local/layers_v2.bin and metadata to .local/layers_v2.meta.json.
pub fn collect_layers(g: &Model, q: &Model) {
    assert!(g.g && !q.g);
    let mut bin = BufWriter::new(File::create(".local/layers_v2.bin").unwrap());
    let mut meta_rows = Vec::new();
    let rows: Vec<_> = include_str!("../benchmarks/anchors_v2.tsv")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect();
    for (idx, line) in rows.iter().enumerate() {
        let mut it = line.split('\t');
        let cat = it.next().unwrap();
        let raw_prompt = it.next().unwrap();
        let prompt = raw_prompt.replace("\\n", "\n");

        // Gemma two-step pass (head + last)
        let gin = g.prompt(&prompt);
        let (glast, ghead) = gin.split_last().unwrap();
        g.watch_names(GEMMA_HEAD_LAYERS, None);
        g.decode_silent(ghead);
        for s in 0..GEMMA_HEAD_LAYERS.len() {
            write_f32s(&mut bin, &g.read_slot(s as i32));
        }
        g.watch_names(GEMMA_LAST_LAYERS, None);
        let gtok = g.decode(&[*glast]);
        assert_ne!(gtok, -2);
        let (gtop, gent, ggap) = g.top_distribution(4);
        for s in 0..GEMMA_LAST_LAYERS.len() {
            write_f32s(&mut bin, &g.read_slot(s as i32));
        }
        g.off();

        // Qwen two-step pass (head + last)
        let qin = q.prompt(&prompt);
        let (qlast, qhead) = qin.split_last().unwrap();
        q.watch_names(QWEN_HEAD_LAYERS, None);
        q.decode_silent(qhead);
        for s in 0..QWEN_HEAD_LAYERS.len() {
            write_f32s(&mut bin, &q.read_slot(s as i32));
        }
        q.watch_names(QWEN_LAST_LAYERS, None);
        let qtok = q.decode(&[*qlast]);
        assert_ne!(qtok, -2);
        let (qtop, qent, qgap) = q.top_distribution(4);
        for s in 0..QWEN_LAST_LAYERS.len() {
            write_f32s(&mut bin, &q.read_slot(s as i32));
        }
        q.off();

        meta_rows.push(serde_json::json!({
            "id": idx,
            "category": cat,
            "prompt": prompt,
            "g_entropy": gent,
            "g_gap": ggap,
            "g_p1": gtop[0].1,
            "q_entropy": qent,
            "q_gap": qgap,
            "q_p1": qtop[0].1
        }));
        if (idx + 1) % 50 == 0 || idx + 1 == rows.len() {
            eprintln!("collect-layers: {}/{}", idx + 1, rows.len());
        }
    }
    bin.flush().unwrap();
    let meta = serde_json::json!({
        "count": rows.len(),
        "gemma_width": g.width(),
        "qwen_width": q.width(),
        "gemma_head_layers": GEMMA_HEAD_LAYERS,
        "gemma_last_layers": GEMMA_LAST_LAYERS,
        "qwen_head_layers": QWEN_HEAD_LAYERS,
        "qwen_last_layers": QWEN_LAST_LAYERS,
        "rows": meta_rows
    });
    std::fs::write(
        ".local/layers_v2.meta.json",
        serde_json::to_string_pretty(&meta).unwrap(),
    )
    .unwrap();
    println!(
        "{}",
        serde_json::json!({"collected": rows.len(), "bin": ".local/layers_v2.bin", "meta": ".local/layers_v2.meta.json"})
    );
}
