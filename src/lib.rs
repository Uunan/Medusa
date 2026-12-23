pub mod model_registry {
    use serde_json::Value;
    use std::{
        fs::{self, File},
        io::Read,
        path::Path,
    };
    pub fn inspect(dir: &Path) -> Value {
        let read =
            |p: &str| serde_json::from_slice::<Value>(&fs::read(dir.join(p)).unwrap()).unwrap();
        let c = read("config.json");
        let cfg = c.get("text_config").unwrap_or(&c);
        let mut tensors = serde_json::Map::new();
        for entry in fs::read_dir(dir).unwrap() {
            let p = entry.unwrap().path();
            if !p.extension().is_some_and(|x| x == "safetensors") {
                continue;
            }
            let mut f = File::open(p).unwrap();
            let mut b = [0; 8];
            f.read_exact(&mut b).unwrap();
            let n = u64::from_le_bytes(b);
            assert!(n < 100_000_000);
            let mut data = vec![0; n as usize];
            f.read_exact(&mut data).unwrap();
            let mut h: serde_json::Map<String, Value> = serde_json::from_slice(&data).unwrap();
            h.remove("__metadata__");
            assert_eq!(
                h.values()
                    .map(|t| t["data_offsets"][1].as_u64().unwrap())
                    .max()
                    .unwrap()
                    + 8
                    + n,
                f.metadata().unwrap().len()
            );
            for (k, mut v) in h {
                v.as_object_mut().unwrap().remove("data_offsets");
                assert!(tensors.insert(k, v).is_none());
            }
        }
        let shape = &tensors
            .iter()
            .find(|(k, _)| k.ends_with("embed_tokens.weight"))
            .unwrap()
            .1["shape"];
        assert_eq!(shape[1], cfg["hidden_size"]);
        let count = |s: &str| {
            tensors
                .keys()
                .filter(|k| k.starts_with("model.") && k.ends_with(s))
                .count()
        };
        let full = count(".self_attn.q_proj.weight");
        let linear = count(".linear_attn.in_proj_qkv.weight");
        assert_eq!(
            full + linear,
            cfg["num_hidden_layers"].as_u64().unwrap() as usize
        );
        serde_json::json!({"architecture":c["architectures"][0],"embedding":shape,"full_or_windowed":full,"linear":linear,"dense":count(".mlp.down_proj.weight"),"expert_keys":tensors.keys().filter(|k|k.contains("expert")).count(),"tensors":tensors})
    }
}
