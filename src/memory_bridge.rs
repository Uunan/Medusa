//! Cross attention over paired calibration states. Never load benchmark answers.
use std::fs;
type Rows = Vec<Vec<f32>>;
fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn unit(mut a: Vec<f32>) -> Vec<f32> {
    let norm = dot(&a, &a).sqrt().max(1e-8);
    for x in &mut a {
        *x /= norm;
    }
    a
}
fn center(mut rows: Rows) -> (Vec<f32>, Rows) {
    let mut mean = vec![0.; rows[0].len()];
    for row in &rows {
        assert_eq!(row.len(), mean.len());
        for (v, x) in mean.iter_mut().zip(row) {
            *v += x / rows.len() as f32;
        }
    }
    for row in &mut rows {
        for (v, m) in row.iter_mut().zip(&mean) {
            *v -= m;
        }
    }
    (mean, rows)
}
struct Bank {
    mean: Vec<f32>,
    keys: Rows,
    values: Rows,
}
impl Bank {
    fn new(src: Rows, dst: Rows) -> Self {
        assert_eq!(src.len(), dst.len());
        let (mean, x) = center(src);
        let (_, values) = center(dst);
        Self {
            mean,
            keys: x.into_iter().map(unit).collect(),
            values,
        }
    }
    fn read(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.mean.len());
        let key = unit(x.iter().zip(&self.mean).map(|(x, m)| x - m).collect());
        let mut weights: Vec<_> = self
            .keys
            .iter()
            .map(|k| (dot(k, &key) / 0.15).exp())
            .collect();
        let total: f32 = weights.iter().sum();
        let mut out = vec![0.; self.values[0].len()];
        for (w, v) in weights.iter_mut().zip(&self.values) {
            *w /= total;
            for (y, x) in out.iter_mut().zip(v) {
                *y += *w * x;
            }
        }
        out
    }
}
pub struct Memory {
    forward: Bank,
    reverse: Bank,
    shortcut: Bank,
}
impl Memory {
    pub fn load() -> Self {
        let data = fs::read_to_string(".local/reverse-hidden.jsonl").expect("run collect-reverse");
        let mut columns: [Rows; 4] = Default::default();
        for line in data.lines() {
            let row: [Vec<f32>; 4] = serde_json::from_str(line).unwrap();
            for (c, x) in columns.iter_mut().zip(row) {
                c.push(x);
            }
        }
        let [x, y, z, w] = columns;
        assert_eq!(x.len(), 40);
        Self {
            forward: Bank::new(x.clone(), y),
            reverse: Bank::new(z, w.clone()),
            shortcut: Bank::new(x, w),
        }
    }
    pub fn send(&self, x: &[f32]) -> Vec<f32> {
        self.forward.read(x)
    }
    pub fn receive(&self, x: &[f32], z: &[f32], innovation: bool) -> Vec<f32> {
        let mut result = self.reverse.read(z);
        if innovation {
            // Remove the update predictable from the receiver's own earlier state.
            for (d, p) in result.iter_mut().zip(self.shortcut.read(x)) {
                *d -= p;
            }
        }
        result
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attention_prefers_matching_key() {
        let bank = Bank::new(vec![vec![1.], vec![-1.]], vec![vec![5., 1.], vec![1., 5.]]);
        assert!(bank.read(&[1.])[0] > 1.99);
        assert_eq!(bank.read(&[0.]), vec![0., 0.]);
    }
}
