//! Semantic hidden-state router calibrated exclusively on benchmark-disjoint anchors_v2.tsv.
use serde_json::Value;

pub struct SemanticRouter {
    pub layer: String,
    pub mean: Vec<f32>,
    pub weights: Vec<f32>,
    pub bias: f32,
    pub g_ent_mean: f32,
    pub g_ent_std: f32,
    pub q_ent_mean: f32,
    pub q_ent_std: f32,
}

fn vec_f32(v: &Value) -> Vec<f32> {
    serde_json::from_value(v.clone()).unwrap()
}

impl SemanticRouter {
    pub fn load() -> Self {
        let path = ".local/semantic-router.json";
        let v: Value = serde_json::from_slice(
            &std::fs::read(path)
                .expect("missing .local/semantic-router.json; run analyze_layers.py --export"),
        )
        .unwrap();
        let mean = vec_f32(&v["mean"]);
        let weights = vec_f32(&v["weights"]);
        assert_eq!(mean.len(), weights.len());
        Self {
            layer: v["layer"].as_str().unwrap().to_string(),
            mean,
            weights,
            bias: v["bias"].as_f64().unwrap() as f32,
            g_ent_mean: v["g_ent_mean"].as_f64().unwrap() as f32,
            g_ent_std: v["g_ent_std"].as_f64().unwrap() as f32,
            q_ent_mean: v["q_ent_mean"].as_f64().unwrap() as f32,
            q_ent_std: v["q_ent_std"].as_f64().unwrap() as f32,
        }
    }

    pub fn technical_prob(&self, hidden: &[f32]) -> f32 {
        assert_eq!(hidden.len(), self.mean.len());
        let mut z = f64::from(self.bias);
        for ((&h, &m), &w) in hidden.iter().zip(&self.mean).zip(&self.weights) {
            z += (f64::from(h) - f64::from(m)) * f64::from(w);
        }
        (1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())) as f32
    }

    pub fn prefer_qwen(&self, hidden: &[f32], prompt_len: usize) -> bool {
        // Never route long-context key-value prompts (>512 bytes) away from Gemma.
        if prompt_len > 512 {
            return false;
        }
        self.technical_prob(hidden) >= 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logistic_probability_behaves_monotonically() {
        let r = SemanticRouter {
            layer: "l_out-10".into(),
            mean: vec![0.0, 0.0],
            weights: vec![1.0, -1.0],
            bias: 0.0,
            g_ent_mean: 0.5,
            g_ent_std: 0.5,
            q_ent_mean: 0.5,
            q_ent_std: 0.5,
        };
        assert!(r.technical_prob(&[2.0, -1.0]) > 0.9);
        assert!(r.technical_prob(&[-2.0, 1.0]) < 0.1);
        assert!(r.prefer_qwen(&[2.0, -1.0], 100));
        assert!(!r.prefer_qwen(&[2.0, -1.0], 600));
    }
}
