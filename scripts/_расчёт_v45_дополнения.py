#!/usr/bin/env python3
"""Точечные пересчёты для ИУС v4.5 по итогам независимого рецензирования 24.12.2026.

Не изменяет ни один замороженный файл (`eval_trackb_v42_draft.json`, `bench_d3_preregistered.json`,
`_d2_dev300_frozen.json`, `stats_v4.json`). Сохраняет `eval_v45_addendum.json`.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA))
import _оценить_трекБ_v42_draft as v42  # noqa: E402


def wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    hlf = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return [round(100.0 * max(0.0, ctr - hlf), 1), round(100.0 * min(1.0, ctr + hlf), 1)]


def boot_mean_ci(diffs: list[float], n_boot: int = 10000, seed: int = 2026) -> dict:
    rng = random.Random(seed)
    n = len(diffs)
    obs = sum(diffs) / n
    means = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    means.sort()
    return {
        "delta": round(obs, 4),
        "ci95": [round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)],
    }


def main() -> None:
    key1, unified, _, _ = v42.load_all_grades_with_trackb_draft()
    holdout_meta = json.loads((DATA / "_holdout_queries_v4.json").read_text(encoding="utf-8"))
    holdout_qidx = [q["q_idx"] for q in holdout_meta["queries"]]
    ev42 = json.loads((DATA / "eval_trackb_v42_draft.json").read_text(encoding="utf-8"))
    excl = set(ev42["ethics_excluded_holdout_qidx"])
    clean_ho = [q for q in holdout_qidx if q not in excl]

    perside = json.loads((DATA / "bench_ir_perside.json").read_text(encoding="utf-8"))
    k60_qidx = perside["k60_q_idx"]
    e5_concat = json.loads((DATA / "bench_ir_e5_small.json").read_text(encoding="utf-8"))
    bge_concat = json.loads((DATA / "bench_ir_bgem3.json").read_text(encoding="utf-8"))
    abl = json.loads((DATA / "bench_ablation_neural_cpu.json").read_text(encoding="utf-8"))
    s2 = json.loads((DATA / "stats_v2.json").read_text(encoding="utf-8"))

    def lookup(qid: int, pk: str, status: str = "ok") -> str | None:
        if status in ("empty", "too_long", "mono_only", "abstain_neg_guard", None, "") or not pk:
            return None
        pk_n = v42.norm_pair(pk)
        if pk_n == "|||":
            return None
        return unified.get((qid, pk_n), "UNGRADED")

    # 1. mMiniLM-L12 Horvitz-Thompson post-stratified estimate (matched=13, new=197)
    mm_preds = [
        p for p in abl["models"]["E_mMiniLM_L12_CPU"]["preds"]
        if p.get("status") != "too_long" and float(p.get("cos", p.get("score", 0.0))) >= 0.80
    ]
    mm_matched = [p for p in mm_preds if p.get("matched_rid")]
    mm_new = [p for p in mm_preds if not p.get("matched_rid")]
    strata_defs = [("ge_0.88", 0.88, 2.0), ("0.82_0.88", 0.82, 0.88), ("lt_0.82", 0.80, 0.82)]
    N_h = {
        nm: sum(1 for p in mm_new if lo <= float(p.get("cos", p.get("score", 0.0))) < hi)
        for nm, lo, hi in strata_defs
    }
    st2 = s2["E_mMiniLM_strata"]
    # Check exact matched distribution via unified grades (all 13 should be '2')
    m_dist = Counter()
    for p in mm_matched:
        pk = v42.clean_pk(p.get("primary", ""), p.get("counterpart", ""))
        g = unified.get((p["q_idx"], pk))
        if g is None:
            pk_rev = v42.clean_pk(p.get("counterpart", ""), p.get("primary", ""))
            g = unified.get((p["q_idx"], pk_rev))
        m_dist[str(g)] += 1
    # Check if sample in E_mMiniLM_strata (n012=14,14,12 -> sum 40) vs updated r2 (16,17,12 -> sum 45)
    # Re-load directly from unified grades for the actual sampled new items (using matched_rid == None!)
    h_counts: dict[str, Counter] = {nm: Counter() for nm, _, _ in strata_defs}
    for p in mm_new:
        cos = float(p.get("cos", p.get("score", 0.0)))
        nm = "ge_0.88" if cos >= 0.88 else ("0.82_0.88" if cos >= 0.82 else "lt_0.82")
        pk = v42.clean_pk(p.get("primary", ""), p.get("counterpart", ""))
        g = unified.get((p["q_idx"], pk))
        if g is None:
            # Try reversed pair just in case
            pk_rev = v42.clean_pk(p.get("counterpart", ""), p.get("primary", ""))
            g = unified.get((p["q_idx"], pk_rev))
        if g is not None:
            h_counts[nm][g] += 1
    # Compute HT post-stratified estimates for both P@1 strict and err0
    total_N = len(mm_preds)
    m_n = len(mm_matched)
    m_g2 = m_dist.get("2", 0)
    m_g0 = m_dist.get("0", 0)

    def ht_estimate(target: str) -> dict:
        num = m_g2 if target == "2" else m_g0
        var_sum = 0.0
        w_list: list[float] = [1.0] * m_n
        new_num = 0.0
        new_den = 0.0
        for nm, _, _ in strata_defs:
            Nh = N_h[nm]
            nh = sum(h_counts[nm][x] for x in ("0", "1", "2"))
            kh = h_counts[nm][target]
            ph = kh / nh if nh else 0.0
            new_num += Nh * ph
            new_den += Nh
            wh = Nh / nh if nh else 0.0
            w_list.extend([wh] * nh)
            # Stratified variance with FPC
            fpc = (Nh - nh) / (Nh - 1) if Nh > 1 and nh > 0 else 0.0
            var_h = (Nh ** 2) * fpc * ph * (1.0 - ph) / max(1, nh) if nh > 1 else 0.0
            var_sum += var_h
        p_comb = (num + new_num) / total_N
        p_new = new_num / new_den
        se = math.sqrt(var_sum) / total_N
        n_eff = (sum(w_list) ** 2) / sum(w * w for w in w_list)
        return {
            "new_197_pct": round(100.0 * p_new, 1),
            "combined_210_pct": round(100.0 * p_comb, 1),
            "wald_fpc_ci95_pct": [round(100.0 * max(0.0, p_comb - 1.959964 * se), 1), round(100.0 * min(1.0, p_comb + 1.959964 * se), 1)],
            "kish_n_eff": round(n_eff, 2),
        }

    # Also compute qmark bounds within sampled strata (setting '?' to '0' vs '2')
    def ht_qbound(q_fill: str) -> dict:
        out_b = {}
        for target in ("2", "0"):
            num = m_g2 if target == "2" else m_g0
            new_num = 0.0
            for nm, _, _ in strata_defs:
                Nh = N_h[nm]
                nh_tot = sum(h_counts[nm][x] for x in ("0", "1", "2", "?"))
                kh = h_counts[nm][target] + (h_counts[nm]["?"] if q_fill == target else 0)
                new_num += Nh * (kh / nh_tot if nh_tot else 0.0)
            out_b[target] = round(100.0 * (num + new_num) / total_N, 1)
        return out_b

    mminilm_ht = {
        "total_ge_080": total_N,
        "matched_count": m_n,
        "matched_dist": dict(m_dist),
        "new_pool_count": len(mm_new),
        "strata_N_h": N_h,
        "strata_sample_counts": {k: dict(v) for k, v in h_counts.items()},
        "strata_n012": {k: sum(v[x] for x in ("0", "1", "2")) for k, v in h_counts.items()},
        "strata_qmark": {k: v["?"] for k, v in h_counts.items()},
        "P1_strict": ht_estimate("2"),
        "err0": ht_estimate("0"),
        "ht_qmark_bounds_q_eq_0": ht_qbound("0"),
        "ht_qmark_bounds_q_eq_2": ht_qbound("2"),
    }

    # 2. K=60 D** vs BGE_M3_RRF_concat@30 full 6-point (u1, lam) grid + 10000 bootstrap + '?' sensitivity
    k60_d2 = {q: lookup(q, perside["d2_preds"][str(q)].get("pair_key", ""), "ok" if perside["d2_preds"][str(q)].get("status") == "bilingual" and perside["d2_preds"][str(q)].get("pair_key") else "empty") for q in k60_qidx}
    rrf_c_sorted = sorted([p for p in bge_concat["preds_hybrid_rrf"] if p["q_idx"] in set(k60_qidx)], key=lambda x: float(x.get("score") or 0.0), reverse=True)
    rrf_c_t30_ids = {p["q_idx"] for p in rrf_c_sorted[:30]}
    k60_rrf_c_all = {p["q_idx"]: lookup(p["q_idx"], p.get("pair_key", ""), "ok") for p in bge_concat["preds_hybrid_rrf"] if p["q_idx"] in set(k60_qidx)}
    k60_rrf_c_t30 = {q: (k60_rrf_c_all[q] if q in rrf_c_t30_ids else None) for q in k60_qidx}

    def u_of(g: str | None, u1: float, lam: float, q_val: float = 0.0) -> float:
        if g == "2":
            return 1.0
        if g == "1":
            return u1
        if g == "0":
            return -lam
        if g == "?":
            return q_val
        return 0.0

    k60_u_grid = {}
    for u1 in (0.25, 0.5):
        for lam in (0.5, 1.0, 2.0):
            diffs = [u_of(k60_d2[q], u1, lam) - u_of(k60_rrf_c_t30[q], u1, lam) for q in k60_qidx]
            u_d = sum(u_of(k60_d2[q], u1, lam) for q in k60_qidx) / len(k60_qidx)
            u_r = sum(u_of(k60_rrf_c_t30[q], u1, lam) for q in k60_qidx) / len(k60_qidx)
            k60_u_grid[f"u1={u1}_lam={lam}"] = {
                "D**": round(u_d, 4),
                "BGE_RRF_c@30": round(u_r, 4),
                **boot_mean_ci(diffs, 10000, 2026),
            }

    k60_q_sens = {}
    for lbl, qd, qr in [
        ("q=0 (main)", 0.0, 0.0),
        ("q->2 (+1)", 1.0, 1.0),
        ("q->0 (-1)", -1.0, -1.0),
        ("adversarial (D**=-1, RRF=+1)", -1.0, 1.0),
    ]:
        diffs = [u_of(k60_d2[q], 0.25, 1.0, qd) - u_of(k60_rrf_c_t30[q], 0.25, 1.0, qr) for q in k60_qidx]
        k60_q_sens[lbl] = {
            "D**": round(sum(u_of(k60_d2[q], 0.25, 1.0, qd) for q in k60_qidx) / len(k60_qidx), 4),
            "BGE_RRF_c@30": round(sum(u_of(k60_rrf_c_t30[q], 0.25, 1.0, qr) for q in k60_qidx) / len(k60_qidx), 4),
            **boot_mean_ci(diffs, 10000, 2026),
        }

    # 3. Bootstrap ΔAURC@40% for BGE-M3 RRF concat vs per-side on K=60 (10000 paired resamples)
    rrf_p_map = {p["q_idx"]: p for p in perside["bgem3_perside"]["preds_rrf"]}
    rrf_c_map = {p["q_idx"]: p for p in bge_concat["preds_hybrid_rrf"]}
    pair_items = []
    for q in k60_qidx:
        pc, pp = rrf_c_map[q], rrf_p_map[q]
        gc = lookup(q, pc.get("pair_key", ""), "ok")
        gp = lookup(q, pp.get("pair_key", ""), "ok")
        pair_items.append((float(pc.get("score") or 0.0), gc, float(pp.get("score") or 0.0), gp))

    def _aurc40_from_scored(sc_g_list: list[tuple[float, str | None]]) -> float:
        a = v42.aurc_full_analysis(sc_g_list, len(sc_g_list), 0.40)
        val = a.get("aurc_40_excl_pct")
        return float(val) if val is not None else 0.0

    obs_c = _aurc40_from_scored([(x[0], x[1]) for x in pair_items])
    obs_p = _aurc40_from_scored([(x[2], x[3]) for x in pair_items])
    rng = random.Random(2026)
    boot_da = []
    n_k = len(pair_items)
    for _ in range(10000):
        samp = [pair_items[rng.randrange(n_k)] for _ in range(n_k)]
        ac = _aurc40_from_scored([(x[0], x[1]) for x in samp])
        ap = _aurc40_from_scored([(x[2], x[3]) for x in samp])
        boot_da.append(ac - ap)
    boot_da.sort()
    daurc_rrf = {
        "concat_aurc40_pct": round(obs_c, 2),
        "perside_aurc40_pct": round(obs_p, 2),
        "delta_concat_minus_perside_pp": round(obs_c - obs_p, 2),
        "ci95_pp": [round(boot_da[250], 2), round(boot_da[9750], 2)],
        "p_boot_two_sided": round(min(1.0, 2.0 * min(sum(1 for d in boot_da if d <= 0), sum(1 for d in boot_da if d >= 0)) / 10000.0), 4),
    }

    # 4. Holdout n=79: full 6-point U grid AND coverage-matched top-35 D** vs BGE_M3_RRF_perside
    ho_braw = {q: lookup(q, perside["b_raw_holdout"][str(q)].get("pair_key", ""), "ok" if perside["b_raw_holdout"][str(q)].get("status", "empty") != "empty" and perside["b_raw_holdout"][str(q)].get("pair_key") else "empty") for q in clean_ho}
    ho_bbi = {q: lookup(q, perside["b_raw_holdout"][str(q)].get("pair_key", ""), "ok" if perside["b_raw_holdout"][str(q)].get("status") in ("word_example", "translation") and perside["b_raw_holdout"][str(q)].get("pair_key") and (perside["b_raw_holdout"][str(q)].get("counterpart") or "").strip() else "empty") for q in clean_ho}
    ho_d2 = {q: lookup(q, perside["d2_preds"][str(q)].get("pair_key", ""), "ok" if perside["d2_preds"][str(q)].get("status") == "bilingual" and perside["d2_preds"][str(q)].get("pair_key") else "empty") for q in clean_ho}
    ho_rrf_map = {p["q_idx"]: p for p in perside["bgem3_perside"]["preds_rrf"]}
    ho_rrf = {q: lookup(q, ho_rrf_map[q].get("pair_key", ""), "ok") for q in clean_ho}

    ho_u_grid = {}
    for u1 in (0.25, 0.5):
        for lam in (0.5, 1.0, 2.0):
            row = {}
            for nm, mp in [("B_raw", ho_braw), ("B_bi", ho_bbi), ("D**", ho_d2), ("BGE_RRF_p", ho_rrf)]:
                row[nm] = round(sum(u_of(mp[q], u1, lam) for q in clean_ho) / len(clean_ho), 4)
            row["delta_D2_minus_RRF"] = boot_mean_ci([u_of(ho_d2[q], u1, lam) - u_of(ho_rrf[q], u1, lam) for q in clean_ho], 10000, 2026)
            ho_u_grid[f"u1={u1}_lam={lam}"] = row

    rrf_ho_sorted = sorted([(q, float(ho_rrf_map[q].get("score") or 0.0)) for q in clean_ho], key=lambda x: x[1], reverse=True)
    # Check tie at rank 35
    score_35 = rrf_ho_sorted[34][1]
    tie_35 = [x for x in rrf_ho_sorted if abs(x[1] - score_35) < 1e-12]
    top35_ids = {q for q, _ in rrf_ho_sorted[:35]}
    ho_rrf_top35 = {q: (ho_rrf[q] if q in top35_ids else None) for q in clean_ho}
    t35_sum = v42.summarize(ho_rrf_top35, clean_ho, len(clean_ho))
    top35_comp = {
        "n_top": 35,
        "tie_count_at_rank_35": len(tie_35),
        "score_at_rank_35": score_35,
        "BGE_RRF_perside_top35": t35_sum,
        "mcnemar_err0_d2_vs_top35": v42.pair_mcnemar(ho_d2, ho_rrf_top35, clean_ho, "err0"),
        "mcnemar_R1_strict_d2_vs_top35": v42.pair_mcnemar(ho_d2, ho_rrf_top35, clean_ho, "R1_strict"),
        "mcnemar_R1_lenient_d2_vs_top35": v42.pair_mcnemar(ho_d2, ho_rrf_top35, clean_ho, "R1_lenient"),
        "bootstrap_delta_U_025_10": boot_mean_ci([u_of(ho_d2[q], 0.25, 1.0) - u_of(ho_rrf_top35[q], 0.25, 1.0) for q in clean_ho], 10000, 2026),
    }

    # Unified Holm m=12 and m=18 check on holdout n=79
    hc = ev42["holdout_clean_excl_ethics"]
    p18 = [x["p_raw"] for x in hc["mcnemar_err0"]] + [x["p_raw"] for x in hc["mcnemar_R1_strict"]] + [x["p_raw"] for x in hc["mcnemar_R1_lenient"]]
    p18_h = v42.holm_adjust(p18)
    p12 = [x["p_raw"] for x in hc["mcnemar_err0"]] + [x["p_raw"] for x in hc["mcnemar_R1_lenient"]]
    p12_h = v42.holm_adjust(p12)
    holm_robust = {
        "m12_err0_BGE_RRF_2_19": p12_h[5],
        "m12_R1_len_BGE_RRF_5_25": p12_h[11],
        "m18_err0_BGE_RRF_2_19": p18_h[5],
        "m18_R1_len_BGE_RRF_5_25": p18_h[17],
    }

    # 5. BM25 (lemma) vs BM25 (surface) McNemar on dev n=300
    c0_abl = {p["q_idx"]: (p.get("status") not in ("empty", "too_long", "mono_only") and bool(p.get("pair_key"))) for p in abl["models"]["C0_BM25_surface"]["preds"]}
    cl_abl = {q["q_idx"]: str(q["model_status"].get("C", "")).startswith("HIT:") for q in key1["queries"]}
    dev_qidx = [q["q_idx"] for q in key1["queries"]]
    a_only = sum(1 for q in dev_qidx if cl_abl.get(q) and not c0_abl.get(q))
    b_only = sum(1 for q in dev_qidx if c0_abl.get(q) and not cl_abl.get(q))
    bm25_cov_test = {"lemma_cov": sum(cl_abl.values()), "surface_cov": sum(c0_abl.values()), "diff_pp": round(100.0 * (sum(cl_abl.values()) - sum(c0_abl.values())) / len(dev_qidx), 2), "lemma_only": a_only, "surface_only": b_only, "p_raw": round(v42.mcnemar_exact(a_only, b_only), 10)}

    # 6. Check K=60 mE5-small@30 perside exact ungraded counts and adversarial sensitivity
    e5p_list = sorted([p for p in perside["me5_perside"]["preds"] if p["q_idx"] in set(k60_qidx)], key=lambda x: float(x.get("score") or 0.0), reverse=True)[:30]
    e5p_t30_ids = {p["q_idx"] for p in e5p_list}
    e5p_ug_ids = [p["q_idx"] for p in e5p_list if lookup(p["q_idx"], p.get("pair_key", ""), "ok") == "UNGRADED"]
    e5p_adv_d2_dist = Counter(k60_d2[q] for q in e5p_ug_ids)

    # 7. Exact K=60 RU/NN k/n for fig7a
    q_txt_all = {q["q_idx"]: q["query"] for q in key1["queries"]}
    k60_ru = [q for q in k60_qidx if not v42.is_nenets_query(q_txt_all[q])]
    k60_nn = [q for q in k60_qidx if v42.is_nenets_query(q_txt_all[q])]
    ru_nn_kn = {}
    for nm, mp in [
        ("D**_hybrid_rrf_guard", k60_d2),
        ("BGE_M3_RRF_concat", k60_rrf_c_all),
        ("BGE_M3_RRF_perside", {p["q_idx"]: lookup(p["q_idx"], p.get("pair_key", ""), "ok") for p in perside["bgem3_perside"]["preds_rrf"] if p["q_idx"] in set(k60_qidx)}),
        ("mE5_small_concat", {p["q_idx"]: lookup(p["q_idx"], p.get("pair_key", ""), "ok") for p in e5_concat["preds"] if p["q_idx"] in set(k60_qidx)}),
        ("BGE_M3_dense_concat", {p["q_idx"]: lookup(p["q_idx"], p.get("pair_key", ""), "ok") for p in bge_concat["preds_dense"] if p["q_idx"] in set(k60_qidx)}),
    ]:
        ru_g = [mp[q] for q in k60_ru if mp[q] in ("0", "1", "2")]
        nn_g = [mp[q] for q in k60_nn if mp[q] in ("0", "1", "2")]
        ru_nn_kn[nm] = {
            "RU_k": sum(1 for g in ru_g if g == "0"), "RU_n": len(ru_g),
            "NN_k": sum(1 for g in nn_g if g == "0"), "NN_n": len(nn_g),
            "NN_ci95": wilson_ci(sum(1 for g in nn_g if g == "0"), len(nn_g)),
        }

    # 8. Holdout B_raw 10/18/23 & dev300 463 + 132 = 595 verification
    out = {
        "mMiniLM_L12_HT_poststrat": mminilm_ht,
        "K60_D2_vs_BGE_RRF_concat_top30_U_grid": k60_u_grid,
        "K60_D2_vs_BGE_RRF_concat_top30_q_sens": k60_q_sens,
        "K60_BGE_RRF_bootstrap_delta_AURC40": daurc_rrf,
        "holdout_n79_U_grid": ho_u_grid,
        "holdout_n79_top35_D2_vs_BGE_RRF_perside": top35_comp,
        "holdout_n79_holm_robust": holm_robust,
        "dev300_BM25_lemma_vs_surface_cov": bm25_cov_test,
        "K60_mE5_perside_top30_ungraded": {"count": len(e5p_ug_ids), "d2_dist_on_ungraded": dict(e5p_adv_d2_dist)},
        "K60_RU_NN_exact_kn": ru_nn_kn,
    }
    (DATA / "eval_v45_addendum.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
