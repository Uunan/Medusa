//! Round 4 experimental profiles: high-rank residual-pull bridges, exact UTF-8 cross-tokenizer
//! prefix fusion, semantic hidden-state routing, and matched zero/mismatch controls.
use super::{
    bridge_v2::{prefill_v2, BridgeConfig, BridgeV2, TransferMode},
    prefix_fusion,
    router::technical,
    semantic_router::SemanticRouter,
    Model,
};
use std::time::Instant;

pub fn handles(name: &str) -> bool {
    matches!(
        name,
        "pull-gemma"
            | "pull-gemma-control"
            | "pull-gemma-mismatch"
            | "pull-qwen"
            | "pull-qwen-control"
            | "pull-qwen-mismatch"
            | "dual-gemma"
            | "dual-gemma-control"
            | "dual-gemma-mismatch"
            | "dual-qwen"
            | "dual-qwen-control"
            | "dual-qwen-mismatch"
            | "sem-pull"
            | "sem-pull-control"
            | "sem-pull-mismatch"
            | "sem-fusion"
            | "sem-fusion-control"
            | "sem-fusion-mismatch"
            | "medusa-v2"
            | "medusa-v2-control"
            | "medusa-v2-mismatch"
            | "kw-dual"
            | "kw-dual-control"
            | "kw-dual-mismatch"
    )
}

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(default)
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
}

fn env_str(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

fn env_bool(key: &str, default: bool) -> bool {
    match std::env::var(key).as_deref() {
        Ok("1" | "true" | "yes") => true,
        Ok("0" | "false" | "no") => false,
        _ => default,
    }
}

pub struct TaskRow {
    pub id: usize,
    pub cat: String,
    pub gold: String,
    pub code: bool,
    pub prompt: String,
}

pub fn load_tasks(args: &[String]) -> Vec<TaskRow> {
    let blind = std::env::var("MEDUSA_BLIND").as_deref() == Ok("1");
    let fresh = !blind && std::env::var("MEDUSA_FRESH").as_deref() == Ok("1");
    let raw = if blind {
        include_str!("../benchmarks/blind.tsv")
    } else if fresh {
        include_str!("../benchmarks/fresh.tsv")
    } else {
        include_str!("../benchmarks/tasks.tsv")
    };
    let mut out = Vec::new();
    for (id, row) in raw.lines().enumerate() {
        if args.len() > 2 && id > 0 {
            break;
        }
        let mut it = row.split('\t');
        let cat = it.next().unwrap().to_string();
        let key = it.next().unwrap();
        let gold = it.next().unwrap().to_string();
        let code = matches!(cat.as_str(), "code" | "debug" | "algorithm");
        let prompt = if args.len() > 2 {
            args[2].clone()
        } else if code && blind && id % 2 == 1 {
            format!("Return only a single integer expression using x, y, digits, parentheses, and standard arithmetic operators. No markdown. {key}")
        } else if code {
            format!("Return only a single Rust integer expression using x, y, decimal literals and + - * / % ( ). No markdown. {key}")
        } else if cat == "long" {
            let data = (0..280)
                .step_by(2)
                .map(|i| {
                    let i = i + key.parse::<usize>().unwrap() % 2;
                    format!(
                        "{}={}\n",
                        i,
                        if i.to_string() == key {
                            gold.parse().unwrap()
                        } else {
                            1000 + (i * 7817) % 9000
                        }
                    )
                })
                .collect::<String>();
            format!("{data}Return only the value for key {key}.")
        } else if cat == "tr" {
            format!("Yalnızca kısa yanıtı yaz. {key}")
        } else {
            format!("Give only the short answer without explanation. {key}")
        };
        out.push(TaskRow {
            id,
            cat,
            gold,
            code,
            prompt,
        });
    }
    out
}

fn pick_mismatch(tasks: &[TaskRow], idx: usize) -> String {
    if tasks.len() <= 1 {
        return "Give only the short answer without explanation. Capital of Iceland?".to_string();
    }
    let cur_cat = &tasks[idx].cat;
    for step in 7..tasks.len() + 7 {
        let j = (idx + step) % tasks.len();
        if &tasks[j].cat != cur_cat && tasks[j].cat != "long" && tasks[j].prompt.len() <= 512 {
            return tasks[j].prompt.clone();
        }
    }
    tasks[(idx + 1) % tasks.len()].prompt.clone()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RoutingKind {
    FixedGemma,
    FixedQwen,
    Semantic,
    Keyword,
}

pub fn run(name: &str, args: &[String]) {
    let mode = if name.ends_with("-control") {
        TransferMode::Zero
    } else if name.ends_with("-mismatch") {
        TransferMode::Mismatch
    } else {
        TransferMode::Matched
    };
    let base = name
        .strip_suffix("-control")
        .or_else(|| name.strip_suffix("-mismatch"))
        .unwrap_or(name);

    let routing = match base {
        "pull-gemma" | "dual-gemma" => RoutingKind::FixedGemma,
        "pull-qwen" | "dual-qwen" => RoutingKind::FixedQwen,
        "sem-pull" | "sem-fusion" | "medusa-v2" => RoutingKind::Semantic,
        "kw-dual" => RoutingKind::Keyword,
        _ => unreachable!(),
    };
    let use_fusion = matches!(
        base,
        "dual-gemma" | "dual-qwen" | "sem-fusion" | "medusa-v2" | "kw-dual"
    );

    // Canonical Round 4 defaults (empirically selected on DEV-60/FRESH-27, prior to BLIND-60).
    let bridge_tag = env_str("MEDUSA_BRIDGE", "v2-late");
    let default_alpha = if base == "sem-fusion" {
        0.0
    } else if use_fusion {
        0.12
    } else {
        0.25
    };
    let default_cap = if use_fusion { 0.12 } else { 0.20 };
    let cfg = BridgeConfig {
        alpha_fwd: env_f32("MEDUSA_ALPHA_FWD", env_f32("MEDUSA_ALPHA", default_alpha)),
        alpha_rev: env_f32("MEDUSA_ALPHA_REV", env_f32("MEDUSA_ALPHA", default_alpha)),
        cap_fwd: env_f32("MEDUSA_CAP_FWD", env_f32("MEDUSA_CAP", default_cap)),
        cap_rev: env_f32("MEDUSA_CAP_REV", env_f32("MEDUSA_CAP", default_cap)),
        donor_max_bytes: env_usize("MEDUSA_DONOR_BYTES", 512),
        skip_if_truncated: env_bool("MEDUSA_SKIP_TRUNC", true),
        early_stop_donor: !use_fusion && env_bool("MEDUSA_EARLY_STOP", true),
        additive: env_bool("MEDUSA_ADDITIVE", false),
        gemma_gate_p1: env_f32("MEDUSA_GEMMA_GATE", 0.55),
    };
    let max_beta = env_f32("MEDUSA_BETA", 0.55);
    let max_fuse_steps = env_usize("MEDUSA_FUSE_STEPS", 12);

    let gemma = Model::new("gemma");
    let qwen = Model::new("qwen");
    let bridge_g = BridgeV2::load(&format!("{bridge_tag}-gemma"));
    let bridge_q = BridgeV2::load(&format!("{bridge_tag}-qwen"));
    let sem_router = (routing == RoutingKind::Semantic || use_fusion).then(SemanticRouter::load);
    let g_ent_stats = sem_router
        .as_ref()
        .map(|r| (r.g_ent_mean, r.g_ent_std))
        .unwrap_or((0.6, 0.5));
    let q_ent_stats = sem_router
        .as_ref()
        .map(|r| (r.q_ent_mean, r.q_ent_std))
        .unwrap_or((0.6, 0.5));

    let panel = args.len() == 2 && std::env::var("MEDUSA_PANEL").as_deref() == Ok("1");
    let probe = args.len() == 2 && std::env::var("MEDUSA_PROBE").as_deref() == Ok("1");
    let tasks = load_tasks(args);

    for (idx, task) in tasks.iter().enumerate() {
        if panel && task.id % 6 != 0 {
            continue;
        }
        if probe && ![6, 25].contains(&task.id) {
            continue;
        }
        let mismatch_q = pick_mismatch(&tasks, idx);
        let begin = Instant::now();

        let mut pre_gemma: Option<(Vec<i32>, Vec<f32>)> = None;
        let (rec_is_gemma, routing_prob) = match routing {
            RoutingKind::FixedGemma => (true, 0.0f32),
            RoutingKind::FixedQwen => (false, 1.0f32),
            RoutingKind::Keyword => {
                let tech = technical(&task.prompt);
                (!tech, if tech { 1.0 } else { 0.0 })
            }
            RoutingKind::Semantic => {
                if task.prompt.len() > 512 {
                    (true, 0.0)
                } else {
                    let sr = sem_router.as_ref().unwrap();
                    let gin = gemma.prompt(&task.prompt);
                    let (_, ghead) = gin.split_last().unwrap();
                    let same_layer = bridge_g.forward.src_layer == sr.layer;
                    if same_layer {
                        gemma.watch_names(&[&sr.layer], None);
                    } else {
                        gemma.watch_names(&[&sr.layer, &bridge_g.forward.src_layer], None);
                    }
                    gemma.decode_silent(ghead);
                    let h_route = gemma.read_slot(0);
                    let h_bridge = if same_layer {
                        h_route.clone()
                    } else {
                        gemma.read_slot(1)
                    };
                    gemma.off();
                    let p = sr.technical_prob(&h_route);
                    let pick_gemma = !sr.prefer_qwen(&h_route, task.prompt.len());
                    if pick_gemma {
                        pre_gemma = Some((gin, h_bridge));
                    }
                    (pick_gemma, p)
                }
            }
        };

        let (rec, donor, bridge, r_scale, d_scale) = if rec_is_gemma {
            (&gemma, &qwen, &bridge_g, g_ent_stats, q_ent_stats)
        } else {
            (&qwen, &gemma, &bridge_q, q_ent_stats, g_ent_stats)
        };

        let (input, pre_x) = match pre_gemma {
            Some((gin, h)) => (gin, Some(h)),
            None => (rec.prompt(&task.prompt), None),
        };
        let can_fuse =
            use_fusion && mode != TransferMode::Zero && task.prompt.len() <= cfg.donor_max_bytes;
        let (mut t, ratios, _) = prefill_v2(
            rec,
            donor,
            bridge,
            &input,
            &task.prompt,
            &mismatch_q,
            cfg,
            mode,
            can_fuse,
            pre_x.as_deref(),
        );

        let mut fusing = can_fuse && t >= 0;
        let mut changes = 0i32;
        let mut first_beta = 0.0f32;
        if fusing {
            let (new_t, beta) =
                prefix_fusion::choose_token(rec, donor, 0, max_beta, r_scale, d_scale);
            first_beta = beta;
            if new_t != t {
                changes += 1;
            }
            t = new_t;
        }
        let first = begin.elapsed().as_secs_f64();

        let mut out = Vec::new();
        let mut n = 0i32;
        let limit = if args.len() > 2 { 240 } else { 20 };
        while t >= 0 && n < limit {
            let bytes = rec.bytes(t);
            out.extend(&bytes);
            n += 1;
            if n < limit {
                t = rec.decode(&[t]);
                if fusing && (n as usize) < max_fuse_steps && t >= 0 {
                    // Advance donor with the exact bytes emitted by receiver (stripping leading
                    // markdown backticks on step 0 so Gemma's formatting doesn't confuse Qwen).
                    let feed: &[u8] = if n == 1 {
                        let s = bytes.iter().position(|&b| b != b'`').unwrap_or(bytes.len());
                        &bytes[s..]
                    } else {
                        &bytes
                    };
                    if feed.is_empty() {
                        // Pure backtick wrapper emitted by receiver; keep donor aligned at start.
                    } else if let Some(ids) = donor.transcode(feed) {
                        fusing = donor.decode(&ids) >= 0;
                    } else {
                        fusing = false;
                    }
                    if fusing {
                        let (new_t, _) = prefix_fusion::choose_token(
                            rec, donor, n as usize, max_beta, r_scale, d_scale,
                        );
                        if new_t != t {
                            changes += 1;
                        }
                        t = new_t;
                    }
                }
            }
        }

        let elapsed = begin.elapsed().as_secs_f64();
        let answer = String::from_utf8_lossy(&out);
        if args.len() > 2 {
            println!("{answer}");
            break;
        }
        let score = t != -2 && medusa::grade(task.code, &answer, &task.gold);
        let mode_str = match mode {
            TransferMode::Zero => "zero",
            TransferMode::Matched => "matched",
            TransferMode::Mismatch => "mismatch",
        };
        println!(
            "{}",
            serde_json::json!({
                "receiver": if rec.g { "gemma" } else { "qwen" },
                "mode": mode_str,
                "routing_prob": routing_prob,
                "fusion_beta": first_beta,
                "changes": changes,
                "relative_delta": ratios,
                "id": task.id,
                "system": name,
                "category": task.cat,
                "question": task.prompt,
                "gold": task.gold,
                "answer": answer,
                "correct": score,
                "error": t == -2,
                "truncated": n == limit,
                "input": input.len(),
                "tokens": n,
                "ttft": first,
                "seconds": elapsed,
                "tps": (n - i32::from(n == limit)) as f64 / (elapsed - first).max(1e-6),
                "peak_rss": super::rss()
            })
        );
    }
}
