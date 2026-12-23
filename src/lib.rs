pub mod model_registry {
    use serde_json::Value;
    /// Only profiles with verified layer names and matching projection widths may share state.
    pub fn route(a: &Value, b: &Value) -> &'static str {
        let (g, q) = if a["architecture"] == "Gemma2ForCausalLM" {
            (a, b)
        } else {
            (b, a)
        };
        if g["expert_keys"] != 0 || q["expert_keys"] != 0 {
            return "unsupported: inspect expert routing before use";
        }
        if g["architecture"] == "Gemma2ForCausalLM"
            && g["embedding"] == serde_json::json!([256000, 2304])
            && g["dense"] == 26
            && g["full_or_windowed"] == 26
            && q["architecture"] == "Qwen3_5ForConditionalGeneration"
            && q["embedding"] == serde_json::json!([248320, 2048])
            && q["linear"] == 18
            && q["full_or_windowed"] == 6
            && q["dense"] == 24
        {
            "dense residual layers 10 and 16; calibrate both directions"
        } else {
            "unsupported: verify templates and residual layers"
        }
    }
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
fn eval(s: &str, x: i64, y: i64) -> Option<i64> {
    fn expr(b: &mut &[u8], min: u8, x: i64, y: i64) -> Option<i64> {
        let (&c, r) = b.split_first()?;
        *b = r;
        let mut v = match c {
            b'x' => x,
            b'y' => y,
            b'(' => {
                let a = expr(b, 0, x, y)?;
                *b = b.strip_prefix(b")")?;
                a
            }
            b'0'..=b'9' => {
                let mut a = (c - 48) as i64;
                while let Some((&d, r)) = b.split_first() {
                    if !d.is_ascii_digit() {
                        break;
                    }
                    a = a.checked_mul(10)?.checked_add((d - 48) as i64)?;
                    *b = r;
                }
                a
            }
            _ => return None,
        };
        while let Some((&op, r)) = b.split_first() {
            let p = match op {
                b'+' | b'-' => 1,
                b'*' | b'/' | b'%' => 2,
                _ => break,
            };
            if p < min {
                break;
            }
            *b = r;
            let w = expr(b, p + 1, x, y)?;
            v = match op {
                b'+' => v.checked_add(w),
                b'-' => v.checked_sub(w),
                b'*' => v.checked_mul(w),
                b'/' => v.checked_div(w),
                _ => v.checked_rem(w),
            }?;
        }
        Some(v)
    }
    let s = s.replace(' ', "");
    let mut b = s.as_bytes();
    let a = expr(&mut b, 0, x, y)?;
    b.is_empty().then_some(a)
}
pub fn grade(code: bool, s: &str, g: &str) -> bool {
    let s = s
        .trim()
        .trim_matches('`')
        .trim()
        .trim_end_matches(['.', ';']);
    if code {
        (1..=32).all(|x| (1..=13).all(|y| eval(s, x, y).is_some_and(|a| Some(a) == eval(g, x, y))))
    } else {
        g.split('|').any(|v| s.to_lowercase() == v.to_lowercase())
    }
}
