"""Analyze cross-layer alignment on .local/layers_v2.bin, fit high-rank v2 bridges,
and calibrate a benchmark-disjoint semantic hidden-state router + confidence normalizer.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def load_dataset(bin_path=".local/layers_v2.bin", meta_path=".local/layers_v2.meta.json"):
    meta = json.loads(Path(meta_path).read_text())
    n = meta["count"]
    gw = meta["gemma_width"]
    qw = meta["qwen_width"]
    gh_names = meta["gemma_head_layers"]
    gl_names = meta["gemma_last_layers"]
    qh_names = meta["qwen_head_layers"]
    ql_names = meta["qwen_last_layers"]

    stride = (len(gh_names) + len(gl_names)) * gw + (len(qh_names) + len(ql_names)) * qw
    raw = np.fromfile(bin_path, dtype=np.float32)
    assert raw.size == n * stride, f"expected {n*stride} floats, got {raw.size}"
    raw = raw.reshape(n, stride)

    pos = 0
    g_head = {}
    for name in gh_names:
        g_head[name] = raw[:, pos : pos + gw].astype(np.float64)
        pos += gw
    g_last = {}
    for name in gl_names:
        g_last[name] = raw[:, pos : pos + gw].astype(np.float64)
        pos += gw
    q_head = {}
    for name in qh_names:
        q_head[name] = raw[:, pos : pos + qw].astype(np.float64)
        pos += qw
    q_last = {}
    for name in ql_names:
        q_last[name] = raw[:, pos : pos + qw].astype(np.float64)
        pos += qw

    return meta, g_head, g_last, q_head, q_last


def fit_ridge_svd(x, y, lam_mult=0.2, max_rank=None, variance_match=False):
    mx = x.mean(0)
    my = y.mean(0)
    a = x - mx
    b = y - my
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    # Drop near-zero centering null mode
    keep = s > 1e-7 * s[0]
    u, s, vt = u[:, keep], s[keep], vt[keep]
    if max_rank is not None and len(s) > max_rank:
        u, s, vt = u[:, :max_rank], s[:max_rank], vt[:max_rank]
    lam = float(s.dot(s)) / len(s) * lam_mult
    # W = vt.T @ diag(s / (s^2 + lam)) @ u.T @ b
    coef = (s / (s * s + lam))[:, None] * (u.T @ b)
    if variance_match:
        pred_tr = (a @ vt.T) @ coef
        scale = np.sqrt(np.sum(b * b) / max(np.sum(pred_tr * pred_tr), 1e-12))
        coef = coef * scale
    return mx, my, vt, coef


def fit_orthogonal_svd(x, y, max_rank=None):
    mx = x.mean(0)
    my = y.mean(0)
    a = x - mx
    b = y - my
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    keep = s > 1e-7 * s[0]
    u, s, vt = u[:, keep], s[keep], vt[keep]
    p, t, wt = np.linalg.svd(b, full_matrices=False)
    keep_y = t > 1e-7 * t[0]
    p, t, wt = p[:, keep_y], t[keep_y], wt[keep_y]
    if max_rank is not None:
        k = min(max_rank, len(s), len(t))
        u, s, vt = u[:, :k], s[:k], vt[:k]
        p, t, wt = p[:, :k], t[:k], wt[:k]
    cross = u.T @ p
    left, d, right = np.linalg.svd(s[:, None] * cross * t, full_matrices=False)
    m = (left @ right) * (d.sum() / s.dot(s))
    return mx, my, vt, m @ wt


def eval_map(fit, x_val, y_val):
    mx, my, vt, out = fit
    pred_ctr = (x_val - mx) @ vt.T @ out
    true_ctr = y_val - my
    ctr_cos = np.mean(
        (pred_ctr * true_ctr).sum(1)
        / (np.linalg.norm(pred_ctr, axis=1) * np.linalg.norm(true_ctr, axis=1) + 1e-12)
    )
    rel_mse = float(np.sum((pred_ctr - true_ctr) ** 2) / max(np.sum(true_ctr**2), 1e-12))
    pred_full = pred_ctr + my
    full_cos = np.mean(
        (pred_full * y_val).sum(1)
        / (np.linalg.norm(pred_full, axis=1) * np.linalg.norm(y_val, axis=1) + 1e-12)
    )
    # Cosine similarity between true disagreement (0) and prediction error norm relative to y_val
    rel_err_full = float(
        np.mean(np.linalg.norm(pred_full - y_val, axis=1) / (np.linalg.norm(y_val, axis=1) + 1e-12))
    )
    return dict(ctr_cos=float(ctr_cos), rel_mse=rel_mse, full_cos=float(full_cos), rel_err_full=rel_err_full)


def best_ridge_cv(x_tr, y_tr, x_va, y_va, ranks=(None, 192), lams=(0.005, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)):
    mx, my = x_tr.mean(0), y_tr.mean(0)
    a, b = x_tr - mx, y_tr - my
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    keep = s > 1e-7 * s[0]
    u, s, vt = u[:, keep], s[keep], vt[keep]
    ub = u.T @ b
    xv_vt = (x_va - mx) @ vt.T
    true_ctr = y_va - my
    true_norm2 = max(float(np.sum(true_ctr**2)), 1e-12)
    true_row_norm = np.linalg.norm(true_ctr, axis=1) + 1e-12
    yv_norm = np.linalg.norm(y_va, axis=1) + 1e-12
    best = None
    for rank in ranks:
        k = len(s) if (rank is None or rank >= len(s)) else rank
        sk, ubk, xvk = s[:k], ub[:k], xv_vt[:, :k]
        s2 = sk * sk
        s_mean = float(np.sum(s2)) / k
        for lam in lams:
            coef = (sk / (s2 + s_mean * lam))[:, None] * ubk
            pred_ctr = xvk @ coef
            rel_mse = float(np.sum((pred_ctr - true_ctr) ** 2) / true_norm2)
            if best is None or rel_mse < best[0]["rel_mse"]:
                ctr_cos = float(
                    np.mean((pred_ctr * true_ctr).sum(1) / (np.linalg.norm(pred_ctr, axis=1) * true_row_norm + 1e-12))
                )
                pred_full = pred_ctr + my
                full_cos = float(
                    np.mean((pred_full * y_va).sum(1) / (np.linalg.norm(pred_full, axis=1) * yv_norm + 1e-12))
                )
                rel_err_full = float(np.mean(np.linalg.norm(pred_full - y_va, axis=1) / yv_norm))
                m = dict(ctr_cos=ctr_cos, rel_mse=rel_mse, full_cos=full_cos, rel_err_full=rel_err_full)
                best = (m, lam, rank)
    return best


def export_map(src_layer, dst_layer, x_all, y_all, lam_mult, max_rank=192, variance_match=False):
    mx, my, vt, out = fit_ridge_svd(x_all, y_all, lam_mult=lam_mult, max_rank=max_rank, variance_match=variance_match)
    return {
        "src_layer": src_layer,
        "dst_layer": dst_layer,
        "target_norm": float(np.median(np.linalg.norm(y_all, axis=1))),
        "src_mean": mx.astype(np.float32).tolist(),
        "dst_mean": my.astype(np.float32).tolist(),
        "basis": vt.astype(np.float32).tolist(),
        "output": out.astype(np.float32).tolist(),
    }


def fit_semantic_router(x_tr, y_tr, x_va, y_va, c_grid=(0.01, 0.05, 0.2, 1.0, 5.0, 25.0, 100.0)):
    """L2-regularized logistic regression via Newton/IRLS in SVD subspace (pure numpy)."""
    mx = x_tr.mean(0)
    a = x_tr - mx
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    k = min(64, len(s) - 1)
    vt = vt[:k]
    z_tr = a @ vt.T
    z_va = (x_va - mx) @ vt.T
    rms = float(np.sqrt(np.mean(z_tr * z_tr))) + 1e-6
    z_tr_n = z_tr / rms
    z_va_n = z_va / rms

    def fit_logreg(Z, y, l2):
        n, d = Z.shape
        w = np.zeros(d)
        b = 0.0
        for _ in range(40):
            logits = np.clip(Z @ w + b, -30, 30)
            p = 1.0 / (1.0 + np.exp(-logits))
            r = p * (1.0 - p) + 1e-6
            g_w = Z.T @ (p - y) + l2 * w
            g_b = np.sum(p - y)
            H_ww = (Z.T * r) @ Z + l2 * np.eye(d)
            H_wb = Z.T @ r
            H_bb = np.sum(r) + 1e-6
            H = np.zeros((d + 1, d + 1))
            H[:d, :d] = H_ww
            H[:d, d] = H_wb
            H[d, :d] = H_wb
            H[d, d] = H_bb
            g = np.append(g_w, g_b)
            step = np.linalg.solve(H, g)
            w -= step[:d]
            b -= step[d]
            if np.linalg.norm(step) < 1e-6:
                break
        return w, b

    best = None
    for l2 in c_grid:
        w, b = fit_logreg(z_tr_n, y_tr, l2)
        logits = z_va_n @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        acc = float(np.mean((p >= 0.5) == (y_va >= 0.5)))
        loss = float(-np.mean(y_va * np.log(p + 1e-9) + (1 - y_va) * np.log(1 - p + 1e-9)))
        if best is None or loss < best[1]:
            best = (acc, loss, l2)
    return best, vt, rms, fit_logreg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="Export calibrated v2 bridge JSONs and semantic router")
    ap.add_argument("--train-n", type=int, default=500)
    args = ap.parse_args()

    meta, g_head, g_last, q_head, q_last = load_dataset()
    n = meta["count"]
    tr = slice(0, args.train_n)
    va = slice(args.train_n, n)
    print(f"Loaded N={n} samples (train={args.train_n}, val={n - args.train_n})")

    # 1. Sample size scaling curve on legacy layers (10->10, 16->16)
    print("\n=== 1. Sample-Size Scaling Curve (Val=120, Legacy l_out-10 & l_out-16) ===")
    for n_sub in [32, 80, 160, 320, args.train_n]:
        sub = slice(0, n_sub)
        m_gq = best_ridge_cv(g_head["l_out-10"][sub], q_last["l_out-10"][sub], g_head["l_out-10"][va], q_last["l_out-10"][va], ranks=(None,))[0]
        m_qg = best_ridge_cv(q_last["l_out-16"][sub], g_last["l_out-16"][sub], q_last["l_out-16"][va], g_last["l_out-16"][va], ranks=(None,))[0]
        m_qg10 = best_ridge_cv(q_head["l_out-10"][sub], g_last["l_out-10"][sub], q_head["l_out-10"][va], g_last["l_out-10"][va], ranks=(None,))[0]
        m_gq16 = best_ridge_cv(g_last["l_out-16"][sub], q_last["l_out-16"][sub], g_last["l_out-16"][va], q_last["l_out-16"][va], ranks=(None,))[0]
        print(
            f"  N={n_sub:3d} | G10h->Q10l cos={m_gq['ctr_cos']:.4f} mse={m_gq['rel_mse']:.4f}"
            f" | Q16l->G16l cos={m_qg['ctr_cos']:.4f} mse={m_qg['rel_mse']:.4f}"
            f" | Q10h->G10l cos={m_qg10['ctr_cos']:.4f} mse={m_qg10['rel_mse']:.4f}"
            f" | G16l->Q16l cos={m_gq16['ctr_cos']:.4f} mse={m_gq16['rel_mse']:.4f}"
        )

    # 2. Full Cross-Layer Matrices
    def scan_pairs(title, src_dict, dst_dict):
        print(f"\n=== {title} ===")
        results = []
        for sname, X in src_dict.items():
            for dname, Y in dst_dict.items():
                m, lam, rank = best_ridge_cv(X[tr], Y[tr], X[va], Y[va], ranks=(192,))
                results.append((m["rel_mse"], m["ctr_cos"], m["full_cos"], m["rel_err_full"], lam, sname, dname))
        results.sort()
        print("  Top 12 pairs (lowest val rel_mse):")
        for mse, ccos, fcos, rerr, lam, sn, dn in results[:12]:
            print(f"    {sn:11s} -> {dn:11s} | rel_mse={mse:.4f} ctr_cos={ccos:.4f} full_cos={fcos:.4f} rel_err={rerr:.4f} lam={lam}")
        return results

    r_gh_ql = scan_pairs("2A. Forward (Gemma receiver -> Qwen donor): G_head -> Q_last", g_head, q_last)
    r_ql_gl = scan_pairs("2B. Reverse (Qwen donor -> Gemma receiver): Q_last -> G_last", q_last, g_last)
    r_qh_gl = scan_pairs("2C. Forward (Qwen receiver -> Gemma donor): Q_head -> G_last", q_head, g_last)
    r_gl_ql = scan_pairs("2D. Reverse (Gemma donor -> Qwen receiver): G_last -> Q_last", g_last, q_last)

    # Also specifically inspect late-donor -> mid/late-receiver pairs
    print("\n=== 2E. Asymmetric Late-Donor -> Receiver Return Pairs ===")
    for title, src_dict, dst_dict, src_cands, dst_cands in [
        ("Q_late -> G_rec", q_last, g_last, ["l_out-15", "l_out-16", "l_out-19", "l_out-21", "l_out-23", "result_norm"], ["l_out-16", "l_out-19", "l_out-22", "l_out-24", "l_out-25", "result_norm"]),
        ("G_late -> Q_rec", g_last, q_last, ["l_out-16", "l_out-19", "l_out-22", "l_out-24", "l_out-25", "result_norm"], ["l_out-15", "l_out-16", "l_out-19", "l_out-21", "l_out-23", "result_norm"]),
    ]:
        print(f"  {title}:")
        for sn in src_cands:
            row_str = f"    {sn:11s} -> "
            parts = []
            for dn in dst_cands:
                m, lam, _ = best_ridge_cv(src_dict[sn][tr], dst_dict[dn][tr], src_dict[sn][va], dst_dict[dn][va], ranks=(192,))
                parts.append(f"{dn.replace('l_out-','L').replace('result_norm','RN')}:{m['rel_mse']:.3f}/{m['ctr_cos']:.3f}")
            print(row_str + "  ".join(parts))

    # 3. Semantic Hidden-State Router (trained strictly on anchors_v2!)
    print("\n=== 3. Semantic Hidden-State Router (Trained ONLY on anchors_v2) ===")
    tech_cats = {"code", "debug", "algorithm", "math"}
    y_all = np.array([1.0 if r["category"] in tech_cats else 0.0 for r in meta["rows"]])
    best_router = None
    for model_tag, layer_dict in [("gemma_head", g_head), ("gemma_last", g_last), ("qwen_last", q_last)]:
        for lname, X in layer_dict.items():
            (acc, loss, l2), _, _, _ = fit_semantic_router(X[tr], y_all[tr], X[va], y_all[va])
            if lname in ("l_out-10", "l_out-11", "l_out-15", "l_out-16", "l_out-19", "l_out-22", "l_out-23"):
                print(f"  {model_tag:10s} {lname:11s}: val_acc={acc*100:.2f}% val_logloss={loss:.4f} (l2={l2})")
            if model_tag == "gemma_head" and (best_router is None or loss < best_router[1]):
                best_router = (acc, loss, l2, lname)

    # 4. Confidence calibration stats on anchors_v2
    g_ents = np.array([r["g_entropy"] for r in meta["rows"]])
    q_ents = np.array([r["q_entropy"] for r in meta["rows"]])
    g_gaps = np.array([r["g_gap"] for r in meta["rows"]])
    q_gaps = np.array([r["q_gap"] for r in meta["rows"]])
    print("\n=== 4. Anchor Confidence Calibration Stats (N=620) ===")
    print(f"  Gemma: entropy mean={g_ents.mean():.3f} std={g_ents.std():.3f} | gap mean={g_gaps.mean():.3f} std={g_gaps.std():.3f}")
    print(f"  Qwen : entropy mean={q_ents.mean():.3f} std={q_ents.std():.3f} | gap mean={q_gaps.mean():.3f} std={q_gaps.std():.3f}")

    if args.export:
        # Export candidate v2 bridge sets for controlled ablations:
        # Set A: Same legacy layers (10 -> 10, 16 -> 16) with N=620 high-rank + dst_mean
        # Set B: Optimal mid-late full-attention layers (G10->Q11, Q19->G19 and Q11->G10, G22->Q19)
        # Set C: Deep late-donor -> late-receiver (G10->Q11, Q23->G22 and Q11->G10, G25->Q21)
        # Set D: Multi-layer return (reverse at L16 + extra_reverse at L22/L19)
        configs = [
            ("v2-l16-gemma", "gemma", "qwen", ("l_out-10", "l_out-10"), ("l_out-16", "l_out-16"), None),
            ("v2-l16-qwen", "qwen", "gemma", ("l_out-10", "l_out-10"), ("l_out-16", "l_out-16"), None),
            ("v2-deep-gemma", "gemma", "qwen", ("l_out-10", "l_out-11"), ("l_out-19", "l_out-19"), None),
            ("v2-deep-qwen", "qwen", "gemma", ("l_out-11", "l_out-10"), ("l_out-22", "l_out-19"), None),
            ("v2-late-gemma", "gemma", "qwen", ("l_out-10", "l_out-11"), ("l_out-23", "l_out-22"), None),
            ("v2-late-qwen", "qwen", "gemma", ("l_out-11", "l_out-10"), ("l_out-25", "l_out-21"), None),
            ("v2-multi-gemma", "gemma", "qwen", ("l_out-10", "l_out-11"), ("l_out-16", "l_out-16"), ("l_out-23", "l_out-22")),
            ("v2-multi-qwen", "qwen", "gemma", ("l_out-11", "l_out-10"), ("l_out-16", "l_out-16"), ("l_out-25", "l_out-21")),
        ]
        for fname, rec, don, (f_src, f_dst), (r_src, r_dst), extra in configs:
            src_h = g_head if rec == "gemma" else q_head
            don_l = q_last if don == "qwen" else g_last
            rec_l = g_last if rec == "gemma" else q_last
            _, f_lam, _ = best_ridge_cv(src_h[f_src][tr], don_l[f_dst][tr], src_h[f_src][va], don_l[f_dst][va], ranks=(192,))
            _, r_lam, _ = best_ridge_cv(don_l[r_src][tr], rec_l[r_dst][tr], don_l[r_src][va], rec_l[r_dst][va], ranks=(192,))
            obj = {
                "receiver": rec,
                "donor": don,
                "forward": export_map(f_src, f_dst, src_h[f_src], don_l[f_dst], f_lam, max_rank=192),
                "reverse": export_map(r_src, r_dst, don_l[r_src], rec_l[r_dst], r_lam, max_rank=192),
                "extra_reverse": None,
            }
            if extra is not None:
                e_src, e_dst = extra
                _, e_lam, _ = best_ridge_cv(don_l[e_src][tr], rec_l[e_dst][tr], don_l[e_src][va], rec_l[e_dst][va], ranks=(192,))
                obj["extra_reverse"] = export_map(e_src, e_dst, don_l[e_src], rec_l[e_dst], e_lam, max_rank=192)
            out_path = Path(f".local/bridge-{fname}.json")
            out_path.write_text(json.dumps(obj, allow_nan=False))
            print(f"  Exported {out_path} (f_lam={f_lam}, r_lam={r_lam})")

        # Export semantic router trained on all 620 benchmark-disjoint anchors using Gemma l_out-10 head
        acc, loss, best_l2, best_layer = best_router
        X = g_head[best_layer]
        mx = X.mean(0)
        a = X - mx
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        k = min(64, len(s) - 1)
        vt = vt[:k]
        z = a @ vt.T
        rms = float(np.sqrt(np.mean(z * z))) + 1e-6
        zn = z / rms
        _, _, _, fit_logreg = fit_semantic_router(X[tr], y_all[tr], X[va], y_all[va])
        w_sub, bias = fit_logreg(zn, y_all, best_l2)
        # Fold back into original 2304-D vector: logit = (x - mx) @ w_full + bias
        w_full = vt.T @ (w_sub / rms)
        router_obj = {
            "layer": best_layer,
            "val_acc": acc,
            "val_logloss": loss,
            "mean": mx.astype(np.float32).tolist(),
            "weights": w_full.astype(np.float32).tolist(),
            "bias": float(bias),
            "g_ent_mean": float(g_ents.mean()),
            "g_ent_std": float(g_ents.std()),
            "q_ent_mean": float(q_ents.mean()),
            "q_ent_std": float(q_ents.std()),
            "g_gap_mean": float(g_gaps.mean()),
            "g_gap_std": float(g_gaps.std()),
            "q_gap_mean": float(q_gaps.mean()),
            "q_gap_std": float(q_gaps.std()),
        }
        Path(".local/semantic-router.json").write_text(json.dumps(router_obj, allow_nan=False))
        print(f"  Exported .local/semantic-router.json (layer={best_layer}, val_acc={acc*100:.2f}%)")


if __name__ == "__main__":
    main()
