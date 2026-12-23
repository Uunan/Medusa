use serde_json::Value;
pub struct Map {
    target_norm: f32,
    mean: Vec<f32>,
    basis: Vec<Vec<f32>>,
    output: Vec<Vec<f32>>,
}
fn vector(v: &Value) -> Vec<f32> {
    serde_json::from_value(v.clone()).unwrap()
}
impl Map {
    fn load(v: &Value) -> Self {
        let rows = |k: &str| {
            v[k].as_array()
                .unwrap()
                .iter()
                .map(vector)
                .collect::<Vec<_>>()
        };
        let m = Self {
            target_norm: v["target_norm"].as_f64().unwrap() as f32,
            mean: vector(&v["mean"]),
            basis: rows("basis"),
            output: rows("output"),
        };
        assert_eq!(m.basis.len(), m.output.len());
        assert!(m.basis.iter().all(|b| b.len() == m.mean.len()));
        m
    }
    pub fn limit(&self, delta: &mut [f32]) {
        let norm = delta.iter().map(|x| x * x).sum::<f32>().sqrt();
        let max = 0.20 * self.target_norm;
        if norm > max {
            for x in delta {
                *x *= max / norm;
            }
        }
    }
    pub fn transfer(&self, x: &[f32], gain: f32) -> Vec<f32> {
        assert_eq!(self.mean.len(), x.len());
        let mut delta = vec![0.; self.output[0].len()];
        for (row, out) in self.basis.iter().zip(&self.output) {
            let weight = row
                .iter()
                .zip(x)
                .zip(&self.mean)
                .map(|((b, a), m)| b * (a - m))
                .sum::<f32>()
                * gain;
            assert_eq!(out.len(), delta.len());
            for (d, w) in delta.iter_mut().zip(out) {
                *d += weight * w;
            }
        }
        delta
    }
}
pub struct Bridge {
    pub forward: Map,
    pub reverse: Map,
}
impl Bridge {
    pub fn load(method: &str) -> Self {
        let data: Value = serde_json::from_slice(
            &std::fs::read(format!(".local/{method}.json")).expect("run research/calibrate.py"),
        )
        .unwrap();
        Self {
            forward: Map::load(&data[0]),
            reverse: Map::load(&data[1]),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn centered_map() {
        let m = Map::load(
            &serde_json::json!({"target_norm":10,"mean":[1,2],"basis":[[0,1]],"output":[[2,3,4]]}),
        );
        assert_eq!(m.transfer(&[1., 2.], 1.), [0.; 3]);
        assert_eq!(m.transfer(&[5., 4.], 0.5), [2., 3., 4.]);
        let mut d = [3., 4.];
        m.limit(&mut d);
        assert_eq!(d, [1.2, 1.6]);
    }
}
