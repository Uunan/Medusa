use super::{Model, Ptr};
extern "C" {
    fn watch(p: Ptr, mask: i32, inject: i32, d: *const f32, dim: i32);
    fn state(p: Ptr, i: i32) -> *const f32;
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
impl Model {
    pub fn off(&self) {
        unsafe { watch(self.p, 0, 0, std::ptr::null(), self.width() as i32) }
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
