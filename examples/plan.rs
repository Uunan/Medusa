//! Discover local models and refuse unsupported residual graphs.
use medusa::model_registry::{inspect, route};
fn main() {
    let mut models = vec![];
    for entry in std::fs::read_dir(".").unwrap() {
        let path = entry.unwrap().path();
        if path.join("config.json").is_file()
            && std::fs::read_dir(&path).unwrap().any(|f| {
                f.unwrap()
                    .path()
                    .extension()
                    .is_some_and(|x| x == "safetensors")
            })
        {
            let v = inspect(&path);
            println!(
                "{} {} {}",
                path.display(),
                v["architecture"],
                v["embedding"]
            );
            models.push(v);
        }
    }
    for (i, a) in models.iter().enumerate() {
        for b in &models[i + 1..] {
            println!(
                "{} + {} => {}",
                a["architecture"],
                b["architecture"],
                route(a, b)
            );
        }
    }
}
