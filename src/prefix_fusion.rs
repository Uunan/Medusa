//! Exact UTF-8 cross-tokenizer prefix probability fusion with confidence-calibrated weighting.
use super::Model;

extern "C" {
    fn terminal(r: super::Ptr, id: i32) -> bool;
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub id: i32,
    pub prob: f32,
    pub stop: bool,
    pub text: String,
}

fn is_stop_or_ws(stop: bool, s: &str) -> bool {
    stop || s.trim().is_empty()
}

fn is_donor_stop(stop: bool, s: &str, step: usize) -> bool {
    let t = s.trim();
    stop || t.is_empty() || (step > 0 && t.chars().all(|c| c == '`'))
}

fn clean_piece(raw: &str, step: usize) -> String {
    if step == 0 {
        raw.trim_start_matches([' ', '\t', '\n', '\r', '`'])
            .to_string()
    } else {
        raw.to_string()
    }
}

/// Prefix compatibility weight in [0, 1] between a receiver candidate token `rec`
/// and a donor token `don` across heterogeneous tokenizers.
pub fn prefix_compat(rec: &str, don: &str) -> f32 {
    if rec.is_empty() || don.is_empty() {
        return 0.0;
    }
    let rl = rec.to_ascii_lowercase();
    let dl = don.to_ascii_lowercase();
    if rl == dl || dl.starts_with(&rl) {
        1.0
    } else if rl.starts_with(&dl) {
        (dl.len() as f32 / rl.len() as f32).clamp(0.25, 1.0)
    } else {
        0.0
    }
}

/// Confidence-calibrated fusion weight beta in [0, max_beta].
/// Uses anchor-calibrated z-scored full-vocabulary entropies and top-1 probabilities.
pub fn adaptive_beta(
    rec_ent: f32,
    don_ent: f32,
    rec_p1: f32,
    don_p1: f32,
    rec_stats: (f32, f32),
    don_stats: (f32, f32),
    max_beta: f32,
) -> f32 {
    if max_beta <= 0.0 || rec_p1 >= 0.97 {
        return 0.0;
    }
    let zr = (rec_ent - rec_stats.0) / rec_stats.1.max(0.1);
    let zd = (don_ent - don_stats.0) / don_stats.1.max(0.1);
    let advantage = 1.0 / (1.0 + (-(zr - zd) * 1.2).exp());
    let unc = (1.0 - rec_p1).clamp(0.0, 1.0);
    let don_conf = don_p1.clamp(0.0, 1.0);
    let gate = (unc * 2.2).clamp(0.0, 1.0) * (0.35 + 0.65 * don_conf);
    (max_beta * advantage * gate).clamp(0.0, max_beta)
}

pub fn fuse_candidates(
    rec_cands: &[Candidate],
    don_cands: &[Candidate],
    step: usize,
    beta: f32,
    eps: f32,
) -> i32 {
    assert!(!rec_cands.is_empty());
    let default_id = if rec_cands[0].stop {
        -1
    } else {
        rec_cands[0].id
    };
    if beta <= 1e-6 {
        return default_id;
    }
    let don_stop_mass: f32 = don_cands
        .iter()
        .filter(|d| is_donor_stop(d.stop, &d.text, step))
        .map(|d| d.prob)
        .sum();

    let mut best_id = default_id;
    let mut best_score = f32::NEG_INFINITY;
    for rc in rec_cands {
        let don_mass = if is_stop_or_ws(rc.stop, &rc.text) {
            don_stop_mass
        } else {
            let mut m = 0.0f32;
            for dc in don_cands {
                if is_donor_stop(dc.stop, &dc.text, step) {
                    continue;
                }
                let w = prefix_compat(&rc.text, &dc.text);
                if w > 0.0 {
                    m += w * dc.prob;
                }
            }
            m
        };
        let s = (1.0 - beta) * (rc.prob + eps).ln() + beta * (don_mass + eps).ln();
        if s > best_score {
            best_score = s;
            best_id = if rc.stop { -1 } else { rc.id };
        }
    }
    best_id
}

fn gather_candidates(m: &Model, k: usize, step: usize) -> (Vec<Candidate>, f32, f32) {
    let (pairs, ent, gap) = m.top_distribution(k);
    let mut out = Vec::with_capacity(pairs.len());
    for (id, prob) in pairs {
        let stop = unsafe { terminal(m.p, id) };
        let text = if stop {
            String::new()
        } else {
            let b = m.bytes(id);
            clean_piece(&String::from_utf8_lossy(&b), step)
        };
        out.push(Candidate {
            id,
            prob,
            stop,
            text,
        });
    }
    (out, ent, gap)
}

/// If step == 0 and the donor's top token is purely a markdown backtick wrapper (e.g. Gemma "`"),
/// step the donor past that single formatting token so we read its actual content distribution.
pub fn skip_donor_wrapper(donor: &Model) {
    let (pairs, _, _) = donor.top_distribution(1);
    if let Some(&(id, prob)) = pairs.first() {
        if prob > 0.4 && !unsafe { terminal(donor.p, id) } {
            let b = donor.bytes(id);
            let s = String::from_utf8_lossy(&b);
            let trimmed = s.trim();
            if !trimmed.is_empty() && trimmed.chars().all(|c| c == '`') {
                let _ = donor.decode(&[id]);
            }
        }
    }
}

pub fn choose_token(
    rec: &Model,
    donor: &Model,
    step: usize,
    max_beta: f32,
    rec_stats: (f32, f32),
    don_stats: (f32, f32),
) -> (i32, f32) {
    if step == 0 {
        skip_donor_wrapper(donor);
    }
    let (rc, r_ent, _) = gather_candidates(rec, 32, step);
    let (dc, d_ent, _) = gather_candidates(donor, 64, step);
    let r_p1 = rc.first().map(|c| c.prob).unwrap_or(1.0);
    let d_p1 = dc.first().map(|c| c.prob).unwrap_or(0.0);
    // When receiver starts with a markdown backtick at step 0, allow fusion to replace it with clean content.
    let eff_r_p1 = if step == 0 && rc.first().is_some_and(|c| !c.stop && c.text.is_empty()) {
        0.35_f32.min(r_p1)
    } else {
        r_p1
    };
    let beta = adaptive_beta(r_ent, d_ent, eff_r_p1, d_p1, rec_stats, don_stats, max_beta);
    let pick = fuse_candidates(&rc, &dc, step, beta, 0.005);
    (pick, beta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_matching_handles_subwords_and_case() {
        assert_eq!(prefix_compat("No", "no"), 1.0);
        assert_eq!(prefix_compat("K", "Kafka"), 1.0);
        assert!(prefix_compat("Kafka", "Ka") > 0.35);
        assert_eq!(prefix_compat("(", "17"), 0.0);
    }

    #[test]
    fn fusion_rescues_uncertain_receiver_with_confident_donor() {
        let rec = vec![
            Candidate {
                id: 1,
                prob: 0.42,
                stop: false,
                text: "3".into(),
            },
            Candidate {
                id: 2,
                prob: 0.38,
                stop: false,
                text: "(".into(),
            },
        ];
        let don = vec![
            Candidate {
                id: 10,
                prob: 0.85,
                stop: false,
                text: "(x".into(),
            },
            Candidate {
                id: 11,
                prob: 0.05,
                stop: false,
                text: "3".into(),
            },
        ];
        assert_eq!(fuse_candidates(&rec, &don, 0, 0.5, 0.005), 2);
        // Zero beta preserves receiver argmax
        assert_eq!(fuse_candidates(&rec, &don, 0, 0.0, 0.005), 1);

        // Closing backtick on donor matches receiver EOG on step > 0
        let rec_end = vec![
            Candidate {
                id: 99,
                prob: 0.55,
                stop: true,
                text: String::new(),
            },
            Candidate {
                id: 4,
                prob: 0.35,
                stop: false,
                text: "+".into(),
            },
        ];
        let don_end = vec![Candidate {
            id: 50,
            prob: 0.90,
            stop: false,
            text: "`".into(),
        }];
        assert_eq!(fuse_candidates(&rec_end, &don_end, 5, 0.5, 0.005), -1);
    }
}
