//! High-rank, multi-layer, manifold-preserving residual-pull bridge with matched controls.
use super::{
    model_adapter::{Adapter, Injection},
    Model,
};
use serde_json::Value;

pub struct MapV2 {
    pub src_layer: String,
    pub dst_layer: String,
    pub target_norm: f32,
    pub src_mean: Vec<f32>,
    pub dst_mean: Vec<f32>,
    pub basis: Vec<Vec<f32>>,
    pub output: Vec<Vec<f32>>,
}

fn vec_f32(v: &Value) -> Vec<f32> {
    serde_json::from_value(v.clone()).unwrap()
}

impl MapV2 {
    pub fn load(v: &Value) -> Self {
        let rows = |k: &str| {
            v[k].as_array()
                .unwrap()
                .iter()
                .map(vec_f32)
                .collect::<Vec<_>>()
        };
        let m = Self {
            src_layer: v["src_layer"].as_str().unwrap().to_string(),
            dst_layer: v["dst_layer"].as_str().unwrap().to_string(),
            target_norm: v["target_norm"].as_f64().unwrap() as f32,
            src_mean: vec_f32(&v["src_mean"]),
            dst_mean: vec_f32(&v["dst_mean"]),
            basis: rows("basis"),
            output: rows("output"),
        };
        assert_eq!(m.basis.len(), m.output.len());
        assert!(m.basis.iter().all(|b| b.len() == m.src_mean.len()));
        assert!(m.output.iter().all(|o| o.len() == m.dst_mean.len()));
        m
    }

    pub fn predict_centered(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.src_mean.len());
        let mut out = vec![0.0f32; self.dst_mean.len()];
        for (row, col) in self.basis.iter().zip(&self.output) {
            let mut w = 0.0f64;
            for ((&b, &a), &m) in row.iter().zip(x).zip(&self.src_mean) {
                w += f64::from(b) * (f64::from(a) - f64::from(m));
            }
            let wf = w as f32;
            for (d, &o) in out.iter_mut().zip(col) {
                *d += wf * o;
            }
        }
        out
    }

    pub fn predict_target(&self, x: &[f32]) -> Vec<f32> {
        let mut out = self.predict_centered(x);
        for (d, &m) in out.iter_mut().zip(&self.dst_mean) {
            *d += m;
        }
        out
    }
}

pub struct BridgeV2 {
    pub receiver_is_gemma: bool,
    pub forward: MapV2,
    pub reverse: MapV2,
    pub extra_reverse: Option<MapV2>,
}

impl BridgeV2 {
    pub fn load(name: &str) -> Self {
        let path = format!(".local/bridge-{name}.json");
        let data: Value = serde_json::from_slice(
            &std::fs::read(&path)
                .unwrap_or_else(|_| panic!("missing {path}; run analyze_layers.py --export")),
        )
        .unwrap();
        let rec = data["receiver"].as_str().unwrap();
        let extra = if data["extra_reverse"].is_null() {
            None
        } else {
            Some(MapV2::load(&data["extra_reverse"]))
        };
        Self {
            receiver_is_gemma: rec == "gemma",
            forward: MapV2::load(&data["forward"]),
            reverse: MapV2::load(&data["reverse"]),
            extra_reverse: extra,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferMode {
    Zero,
    Matched,
    Mismatch,
}

extern "C" {
    fn rewind_gemma(r: super::Ptr, pos: i32) -> bool;
}

#[derive(Clone, Copy, Debug)]
pub struct BridgeConfig {
    pub alpha_fwd: f32,
    pub alpha_rev: f32,
    pub cap_fwd: f32,
    pub cap_rev: f32,
    pub donor_max_bytes: usize,
    pub skip_if_truncated: bool,
    pub early_stop_donor: bool,
    pub additive: bool,
    pub gemma_gate_p1: f32,
}

pub fn tail_bytes(s: &str, max_bytes: usize) -> &str {
    let mut offset = s.len().saturating_sub(max_bytes);
    while !s.is_char_boundary(offset) {
        offset += 1;
    }
    &s[offset..]
}

fn layer_order(name: &str) -> i32 {
    if name == "result_norm" {
        1000
    } else if let Some(n) = name.strip_prefix("l_out-") {
        n.parse::<i32>().unwrap_or(0)
    } else {
        0
    }
}

fn add_unique<'a>(names: &mut Vec<&'a str>, name: &'a str) -> i32 {
    if let Some(pos) = names.iter().position(|&n| n == name) {
        pos as i32
    } else {
        names.push(name);
        (names.len() - 1) as i32
    }
}

fn run_donor(
    donor: &Model,
    prompt: &str,
    bridge: &BridgeV2,
    fwd_vec: Option<&[f32]>,
    cfg: BridgeConfig,
    early_stop: bool,
) -> (Vec<f32>, Option<Vec<f32>>, f32, i32) {
    let tokens = donor.prompt(tail_bytes(prompt, cfg.donor_max_bytes));
    let mut names: Vec<&str> = Vec::new();
    let f_slot = add_unique(&mut names, &bridge.forward.dst_layer);
    let r_slot = add_unique(&mut names, &bridge.reverse.src_layer);
    let e_slot = bridge
        .extra_reverse
        .as_ref()
        .map(|m| add_unique(&mut names, &m.src_layer));

    let stop_slot = if early_stop {
        let mut best_slot = r_slot;
        let mut best_ord = layer_order(&bridge.reverse.src_layer);
        if let (Some(es), Some(em)) = (e_slot, &bridge.extra_reverse) {
            let ord = layer_order(&em.src_layer);
            if ord > best_ord {
                best_slot = es;
                best_ord = ord;
            }
        }
        let _ = best_ord;
        Some(best_slot)
    } else {
        None
    };

    donor.watch_names(&names, stop_slot);
    let mut inj_idx = -1;
    if let Some(vec) = fwd_vec {
        if cfg.alpha_fwd > 0.0 {
            let scaled: Vec<f32>;
            let (mode, slice) = if cfg.additive {
                let mut v: Vec<f32> = vec.iter().map(|&x| x * cfg.alpha_fwd).collect();
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                let max_n = cfg.cap_fwd * bridge.forward.target_norm;
                if norm > max_n && norm > 1e-12 {
                    let s = max_n / norm;
                    for x in &mut v {
                        *x *= s;
                    }
                }
                scaled = v;
                (1, scaled.as_slice())
            } else {
                (2, vec)
            };
            inj_idx = donor.add_injection(&Injection {
                slot: f_slot,
                mode,
                vec: slice,
                reference: None,
                alpha: cfg.alpha_fwd,
                cap: cfg.cap_fwd,
            });
        }
    }

    let d_tok = if early_stop {
        donor.decode_silent(&tokens);
        0
    } else {
        let t = donor.decode(&tokens);
        assert_ne!(t, -2);
        t
    };

    let z1 = donor.read_slot(r_slot);
    let z2 = e_slot.map(|s| donor.read_slot(s));
    let rel_fwd = if inj_idx >= 0 {
        donor.injection_rel(inj_idx)
    } else {
        0.0
    };
    donor.off();
    (z1, z2, rel_fwd, d_tok)
}

fn prep_rev_vec(map: &MapV2, z: &[f32], cfg: BridgeConfig) -> Vec<f32> {
    if cfg.additive {
        let mut v = map.predict_centered(z);
        for x in &mut v {
            *x *= cfg.alpha_rev;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let max_n = cfg.cap_rev * map.target_norm;
        if norm > max_n && norm > 1e-12 {
            let s = max_n / norm;
            for x in &mut v {
                *x *= s;
            }
        }
        v
    } else {
        map.predict_target(z)
    }
}

/// Run bidirectional prefill for BridgeV2 with Matched, Zero, or Norm-Matched Mismatch control.
/// If `keep_donor_logits` is true, donor completes full forward pass (no early stop) so caller can
/// read donor logits / advance donor KV cache.
pub fn prefill_v2(
    rec: &Model,
    donor: &Model,
    bridge: &BridgeV2,
    input: &[i32],
    prompt: &str,
    mismatch_prompt: &str,
    cfg: BridgeConfig,
    mode: TransferMode,
    keep_donor_logits: bool,
    precomputed_head_x: Option<&[f32]>,
) -> (i32, [f32; 2], i32) {
    assert_eq!(rec.g, bridge.receiver_is_gemma);
    assert_ne!(rec.g, donor.g);
    let (last, head) = input.split_last().unwrap();
    if cfg.skip_if_truncated && prompt.len() > cfg.donor_max_bytes {
        rec.off();
        donor.off();
        let tok = if precomputed_head_x.is_some() {
            rec.decode(&[*last])
        } else {
            rec.decode(input)
        };
        return (tok, [0.0, 0.0], -1);
    }

    let x = if let Some(pre) = precomputed_head_x {
        pre.to_vec()
    } else {
        rec.watch_names(&[&bridge.forward.src_layer], None);
        rec.decode_silent(head);
        let h = rec.read_slot(0);
        rec.off();
        h
    };

    let fwd_vec = if cfg.additive {
        bridge.forward.predict_centered(&x)
    } else {
        bridge.forward.predict_target(&x)
    };

    let early = cfg.early_stop_donor && !keep_donor_logits;
    let fwd_arg = match mode {
        TransferMode::Zero => None,
        TransferMode::Matched | TransferMode::Mismatch => Some(fwd_vec.as_slice()),
    };

    // Always run true donor first (needed for Matched, and as norm reference for Mismatch;
    // also keeps exact compute flow for Zero when donor runs uninjected).
    let (z1_true, z2_true, rel_fwd, d_tok_true) = run_donor(
        donor,
        prompt,
        bridge,
        fwd_arg,
        cfg,
        early && mode != TransferMode::Mismatch,
    );

    let (z1_wrong, z2_wrong, d_tok_final) = if mode == TransferMode::Mismatch {
        let (zw1, zw2, _, d_tok_w) = run_donor(donor, mismatch_prompt, bridge, None, cfg, early);
        (Some(zw1), zw2, d_tok_w)
    } else {
        (None, None, d_tok_true)
    };

    // Optional confidence gate on Gemma receiver: peek uninjected last token first;
    // only rewind & inject hidden-state pull if top-1 probability < gemma_gate_p1.
    let mut eff_alpha_rev = cfg.alpha_rev;
    if rec.g && cfg.gemma_gate_p1 > 0.0 && mode != TransferMode::Zero && eff_alpha_rev > 0.0 {
        rec.off();
        let peek_tok = rec.decode(&[*last]);
        assert_ne!(peek_tok, -2);
        let (top, _, _) = rec.top_distribution(1);
        let p1 = top.first().map(|x| x.1).unwrap_or(1.0);
        if p1 >= cfg.gemma_gate_p1 {
            donor.off();
            return (peek_tok, [rel_fwd, 0.0], d_tok_final);
        }
        assert!(unsafe { rewind_gemma(rec.p, head.len() as i32) });
        let scale = ((cfg.gemma_gate_p1 - p1) / cfg.gemma_gate_p1).clamp(0.25, 1.0);
        eff_alpha_rev *= scale;
    }

    let mut rec_names: Vec<&str> = Vec::new();
    let r_slot = {
        rec_names.push(&bridge.reverse.dst_layer);
        0i32
    };
    let e_slot = bridge.extra_reverse.as_ref().map(|em| {
        if let Some(pos) = rec_names.iter().position(|&n| n == em.dst_layer) {
            pos as i32
        } else {
            rec_names.push(&em.dst_layer);
            (rec_names.len() - 1) as i32
        }
    });

    rec.watch_names(&rec_names, None);
    let mut rev_idx = -1;
    if mode != TransferMode::Zero && eff_alpha_rev > 0.0 {
        let mut eff_cfg = cfg;
        eff_cfg.alpha_rev = eff_alpha_rev;
        let v_true = prep_rev_vec(&bridge.reverse, &z1_true, eff_cfg);
        match mode {
            TransferMode::Matched => {
                rev_idx = rec.add_injection(&Injection {
                    slot: r_slot,
                    mode: if cfg.additive { 1 } else { 2 },
                    vec: &v_true,
                    reference: None,
                    alpha: eff_alpha_rev,
                    cap: cfg.cap_rev,
                });
            }
            TransferMode::Mismatch => {
                let v_wrong = prep_rev_vec(&bridge.reverse, z1_wrong.as_ref().unwrap(), eff_cfg);
                rev_idx = rec.add_injection(&Injection {
                    slot: r_slot,
                    mode: if cfg.additive { 4 } else { 3 },
                    vec: &v_wrong,
                    reference: Some(&v_true),
                    alpha: eff_alpha_rev,
                    cap: cfg.cap_rev,
                });
            }
            TransferMode::Zero => {}
        }
        if let (Some(es), Some(em), Some(zt2)) = (e_slot, &bridge.extra_reverse, &z2_true) {
            let v2_true = prep_rev_vec(em, zt2, eff_cfg);
            match mode {
                TransferMode::Matched => {
                    rec.add_injection(&Injection {
                        slot: es,
                        mode: if cfg.additive { 1 } else { 2 },
                        vec: &v2_true,
                        reference: None,
                        alpha: eff_alpha_rev,
                        cap: cfg.cap_rev,
                    });
                }
                TransferMode::Mismatch => {
                    let v2_wrong = prep_rev_vec(em, z2_wrong.as_ref().unwrap(), eff_cfg);
                    rec.add_injection(&Injection {
                        slot: es,
                        mode: if cfg.additive { 4 } else { 3 },
                        vec: &v2_wrong,
                        reference: Some(&v2_true),
                        alpha: eff_alpha_rev,
                        cap: cfg.cap_rev,
                    });
                }
                TransferMode::Zero => {}
            }
        }
    }

    let tok = rec.decode(&[*last]);
    assert_ne!(tok, -2);
    let rel_rev = if rev_idx >= 0 {
        rec.injection_rel(rev_idx)
    } else {
        0.0
    };
    rec.off();
    donor.off();
    let _ = rec.width();
    (tok, [rel_fwd, rel_rev], d_tok_final)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_v2_predicts_centered_and_target() {
        let v = serde_json::json!({
            "src_layer": "l_out-10",
            "dst_layer": "l_out-16",
            "target_norm": 10.0,
            "src_mean": [1.0, 2.0],
            "dst_mean": [10.0, 20.0, 30.0],
            "basis": [[0.0, 1.0]],
            "output": [[2.0, 3.0, 4.0]]
        });
        let m = MapV2::load(&v);
        assert_eq!(m.predict_centered(&[1.0, 2.0]), vec![0.0, 0.0, 0.0]);
        assert_eq!(m.predict_target(&[1.0, 2.0]), vec![10.0, 20.0, 30.0]);
        assert_eq!(m.predict_target(&[5.0, 4.0]), vec![14.0, 26.0, 38.0]);
    }
}
