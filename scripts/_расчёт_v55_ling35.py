#!/usr/bin/env python3
"""v5.5 recalculation: integrates coauthor linguist's blind 35-pair ratings (26.12.2026)
strictly read-only over frozen v4.2/v5.2/v5.4 artifacts.

Outputs:
  - eval_v55_ling35.json (single source of truth for Tables 7a, 7b, 8, Fig. 6a, Fig. 7, prose)
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import openpyxl

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA))
import _оценить_трекБ_v42_draft as v42  # noqa: E402


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    n = a + b + c + d
    r1, r2, c1 = a + b, c + d, a + c
    denom = math.comb(n, c1)
    p_obs = math.comb(r1, a) * math.comb(r2, c) / denom
    p = 0.0
    for x in range(max(0, c1 - r2), min(r1, c1) + 1):
        px = math.comb(r1, x) * math.comb(r2, c1 - x) / denom
        if px <= p_obs + 1e-12:
            p += px
    return round(min(1.0, p), 5)


def load_unified_plus_kok35():
    key1, unified, tb_grades, b24_stats = v42.load_all_grades_with_trackb_draft()
    wb = openpyxl.load_workbook(DATA / "iaa_35_anonymized.xlsx", data_only=True)
    ws = wb["Оценка (35)"]
    k35 = json.loads((DATA / "_ключ_для_лингвистов_ТрекБ_35.json").read_text(encoding="utf-8"))["rows"]

    overrides = {}
    diff_rows = []
    for r in range(2, ws.max_row + 1):
        tid = str(ws.cell(r, 1).value).strip()
        lg = str(int(ws.cell(r, 5).value))
        m = k35[tid]
        pk = v42.norm_pair(m["pair_key"])
        a, b = pk.split("|||", 1)
        old_g = unified.get((m["q_idx"], pk)) or unified.get((m["q_idx"], v42.clean_pk(b, a)))
        overrides[(m["q_idx"], pk)] = lg
        overrides[(m["q_idx"], v42.clean_pk(b, a))] = lg
        if old_g != lg:
            diff_rows.append({"tid": tid, "q_idx": m["q_idx"], "query": m["query"], "stratum": m["stratum"], "old": old_g, "new": lg, "sources": m["sources"]})

    wb.close()
    uni_new = dict(unified)
    uni_new.update(overrides)
    return key1, unified, uni_new, diff_rows


def bootstrap_delta_aurc40(paired_a, paired_b, n_total: int, reps: int = 10000, seed: int = 2026) -> dict:
    """Строго парный бутстреп ΔAURC@40% по ОДИНАКОВОЙ сетке запросов (None = воздержание)."""
    assert len(paired_a) == len(paired_b) == n_total, (len(paired_a), len(paired_b), n_total)
    rng = random.Random(seed)
    n = len(paired_a)
    d_pt = (
        v42.aurc_full_analysis([x for x in paired_a if x is not None], n_total, 0.40)["aurc_40_excl_pct"]
        - v42.aurc_full_analysis([x for x in paired_b if x is not None], n_total, 0.40)["aurc_40_excl_pct"]
    )
    vals = []
    na_skip = 0
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = [paired_a[i] for i in idx if paired_a[i] is not None]
        sb = [paired_b[i] for i in idx if paired_b[i] is not None]
        ra = v42.aurc_full_analysis(sa, n_total, 0.40)
        rb = v42.aurc_full_analysis(sb, n_total, 0.40)
        if ra["max_cov_graded_pct"] < 40.0 or rb["max_cov_graded_pct"] < 40.0:
            na_skip += 1
            continue
        vals.append(ra["aurc_40_excl_pct"] - rb["aurc_40_excl_pct"])
    vals.sort()
    lo = vals[int(0.025 * len(vals))] if vals else 0.0
    hi = vals[int(0.975 * len(vals))] if vals else 0.0
    p_two = 2.0 * min(sum(v <= 0 for v in vals), sum(v >= 0 for v in vals)) / max(1, len(vals))
    return {"delta_a_minus_b": round(d_pt, 2), "ci95": [round(lo, 2), round(hi, 2)], "p_boot": round(min(1.0, p_two), 4), "na_reps": na_skip, "used_reps": len(vals)}


def strict_mc(g1: dict, g2: dict, qids: list[int], metric: str) -> dict:
    b = c = skipped = 0
    for qi in qids:
        x, y = g1.get(qi), g2.get(qi)
        if x == "UNGRADED" or y == "UNGRADED":
            skipped += 1
            continue
        if metric == "err0":
            b1, b2 = (x == "0"), (y == "0")
            if (not b1) and b2:
                b += 1
            elif b1 and (not b2):
                c += 1
        elif metric in ("R@1", "R1_strict"):
            b1, b2 = (x == "2"), (y == "2")
            if b1 and (not b2):
                b += 1
            elif (not b1) and b2:
                c += 1
        elif metric in ("R@1 мягк.", "R1_lenient"):
            b1, b2 = (x in ("1", "2")), (y in ("1", "2"))
            if b1 and (not b2):
                b += 1
            elif (not b1) and b2:
                c += 1
    return {"first_better": b, "second_better": c, "skipped_ungraded": skipped, "p_raw": round(v42.mcnemar_exact(b, c), 5)}


def main() -> None:
    key1, uni_old, uni, diff_rows = load_unified_plus_kok35()
    perside = json.loads((DATA / "bench_ir_perside.json").read_text(encoding="utf-8"))
    d3 = json.loads((DATA / "bench_d3_preregistered.json").read_text(encoding="utf-8"))
    hq = json.loads((DATA / "_holdout_queries_v4.json").read_text(encoding="utf-8"))["queries"]
    hq_text = {int(q["q_idx"]): q["query"] for q in hq}
    excl = {206, 1011}
    h79 = [int(q["q_idx"]) for q in hq if int(q["q_idx"]) not in excl]
    ho_ru = [q for q in h79 if not v42.is_nenets_query(hq_text[q])]
    ho_nn = [q for q in h79 if v42.is_nenets_query(hq_text[q])]

    k60 = [int(x) for x in perside["k60_q_idx"]]
    qtext_dev = {int(q["q_idx"]): q["query"] for q in key1["queries"]}
    k60_ru = [q for q in k60 if not v42.is_nenets_query(qtext_dev[q])]
    k60_nn = [q for q in k60 if v42.is_nenets_query(qtext_dev[q])]

    b_c = json.loads((DATA / "_bm25_lemma_preds_v53.json").read_text(encoding="utf-8"))
    b_g = json.loads((DATA / "_bm25_giella_v54.json").read_text(encoding="utf-8"))["self_pref"]
    ev42 = json.loads((DATA / "eval_trackb_v42_draft.json").read_text(encoding="utf-8"))
    v54 = json.loads((DATA / "eval_v54_clean.json").read_text(encoding="utf-8"))
    b_e5_c = json.loads((DATA / "bench_ir_e5_small.json").read_text(encoding="utf-8"))
    b_bge_c = json.loads((DATA / "bench_ir_bgem3.json").read_text(encoding="utf-8"))

    def lk(qid: int, pk: str, st: str = "ok"):
        if st in ("empty", "too_long", "mono_only", "abstain_neg_guard", None, "") or not pk:
            return None
        pn = v42.norm_pair(pk)
        if pn == "|||":
            return None
        a, b = pn.split("|||", 1)
        return uni.get((qid, pn)) or uni.get((qid, v42.clean_pk(b, a))) or "UNGRADED"

    # === 1. K = 60 ===
    k60_maps, k60_sc = {}, {}
    k60_maps["D**_hybrid_rrf_guard"] = {}
    k60_sc["D**_hybrid_rrf_guard"] = []
    for q in k60:
        p = perside["d2_preds"][str(q)]
        g = lk(q, p.get("pair_key", ""), "ok" if p.get("status") == "bilingual" and p.get("pair_key") else "empty")
        k60_maps["D**_hybrid_rrf_guard"][q] = g
        if g is not None:
            k60_sc["D**_hybrid_rrf_guard"].append((float(p.get("score") or 0.0), g))

    k60_maps["BM25_lemma"] = {}
    k60_sc["BM25_lemma"] = []
    for q in k60:
        p = b_c["k60_preds"][str(q)]
        g = lk(q, p.get("pair_key", ""), p.get("status", "empty"))
        k60_maps["BM25_lemma"][q] = g
        if g is not None:
            k60_sc["BM25_lemma"].append((float(p.get("score") or 0.0), g))

    k60_maps["BM25_giella"] = {q: lk(q, b_g["k60_preds"][str(q)].get("pair_key", ""), b_g["k60_preds"][str(q)].get("status", "empty")) for q in k60}

    # Concat neural on K=60
    for name, src_list in [
        ("mE5_small_concat", b_e5_c["preds"]),
        ("BGE_M3_dense_concat", b_bge_c["preds_dense"]),
        ("BGE_M3_RRF_concat", b_bge_c["preds_hybrid_rrf"]),
    ]:
        pm = {int(p["q_idx"]): p for p in src_list}
        k60_maps[name] = {q: lk(q, pm[q].get("pair_key", ""), "ok") for q in k60}
        k60_sc[name] = [(float(pm[q].get("score") or 0.0), k60_maps[name][q]) for q in k60]
        top30 = {q for _, q in sorted([(float(pm[q].get("score") or 0.0), q) for q in k60], reverse=True)[:30]}
        k60_maps[name + "@30"] = {q: (k60_maps[name][q] if q in top30 else None) for q in k60}

    # Perside neural on K=60
    for name, src_list in [
        ("mE5_small_perside", perside["me5_perside"]["preds"]),
        ("BGE_M3_dense_perside", perside["bgem3_perside"]["preds_dense"]),
        ("BGE_M3_RRF_perside", perside["bgem3_perside"]["preds_rrf"]),
    ]:
        pm = {int(p["q_idx"]): p for p in src_list}
        k60_maps[name] = {q: lk(q, pm[q].get("pair_key", ""), "ok") for q in k60}
        k60_sc[name] = [(float(pm[q].get("score") or 0.0), k60_maps[name][q]) for q in k60]
        top30 = {q for _, q in sorted([(float(pm[q].get("score") or 0.0), q) for q in k60], reverse=True)[:30]}
        k60_maps[name + "@30"] = {q: (k60_maps[name][q] if q in top30 else None) for q in k60}

    k60_summary = {m: v42.summarize(gm, k60, 60) for m, gm in k60_maps.items()}
    k60_curves = {m: v42.aurc_full_analysis(sc, 60, 0.40) for m, sc in k60_sc.items()}
    k60_ru_nn = {}
    for m in ("D**_hybrid_rrf_guard", "BGE_M3_RRF_concat", "BGE_M3_RRF_perside", "mE5_small_concat", "BGE_M3_dense_concat"):
        sr = v42.summarize(k60_maps[m], k60_ru, len(k60_ru))
        sn = v42.summarize(k60_maps[m], k60_nn, len(k60_nn))
        p_fish = fisher_two_sided(sr["dist"]["0"], sr["n012"] - sr["dist"]["0"], sn["dist"]["0"], sn["n012"] - sn["dist"]["0"])
        k60_ru_nn[m] = {
            "RU_k": sr["dist"]["0"], "RU_n": sr["n012"], "RU_err0": sr["err0"],
            "NN_k": sn["dist"]["0"], "NN_n": sn["n012"], "NN_err0": sn["err0"],
            "fisher_p": p_fish,
        }

    # K=60 D** vs BGE_M3_RRF_concat@30 ΔU(0.25, 1.0)
    k60_d2_vs_rrfc30_boot = v42.bootstrap_delta_u(k60_maps["D**_hybrid_rrf_guard"], k60_maps["BGE_M3_RRF_concat@30"], k60, 0.25, 1.0, 10000, 2026)

    # K=60 AURC@40% bootstrap: BGE_M3_RRF_concat vs BGE_M3_RRF_perside
    k60_aurc_rrfc_vs_rrfp = bootstrap_delta_aurc40(k60_sc["BGE_M3_RRF_concat"], k60_sc["BGE_M3_RRF_perside"], 60, 10000, 2026)

    # === 2. HOLDOUT n = 79 ===
    ho_maps, ho_sc, ho_sc_paired = {}, {}, {}
    for m in ("B_raw", "B_bi", "D**_hybrid_rrf_guard", "D***_preregistered", "BM25_lemma", "BM25_giella"):
        ho_maps[m] = {}
    ho_sc["D**_hybrid_rrf_guard"] = []
    ho_sc["D***_preregistered"] = []
    ho_sc_paired["D**_hybrid_rrf_guard"] = []
    ho_sc_paired["D***_preregistered"] = []
    for q in h79:
        p = perside["b_raw_holdout"][str(q)]
        st = p.get("status", "empty"); pk = p.get("pair_key", "")
        ho_maps["B_raw"][q] = lk(q, pk, "ok" if st != "empty" and pk else "empty")
        ho_maps["B_bi"][q] = lk(q, pk, "ok" if st in ("word_example", "translation") and pk and (p.get("counterpart") or "").strip() else "empty")
        pd = perside["d2_preds"][str(q)]
        gd = lk(q, pd.get("pair_key", ""), "ok" if pd.get("status") == "bilingual" and pd.get("pair_key") else "empty")
        ho_maps["D**_hybrid_rrf_guard"][q] = gd
        if gd is not None:
            ho_sc["D**_hybrid_rrf_guard"].append((float(pd.get("score") or 0.0), gd))
            ho_sc_paired["D**_hybrid_rrf_guard"].append((float(pd.get("score") or 0.0), gd))
        else:
            ho_sc_paired["D**_hybrid_rrf_guard"].append(None)
        p3 = d3["holdout_80"][str(q)]
        g3 = lk(q, p3.get("pair_key", ""), "ok" if p3.get("status") == "bilingual" and p3.get("pair_key") else "empty")
        ho_maps["D***_preregistered"][q] = g3
        if g3 is not None:
            ho_sc["D***_preregistered"].append((float(p3.get("score") or 0.0), g3))
            ho_sc_paired["D***_preregistered"].append((float(p3.get("score") or 0.0), g3))
        else:
            ho_sc_paired["D***_preregistered"].append(None)
        pl = b_c["h79_preds"][str(q)]
        ho_maps["BM25_lemma"][q] = lk(q, pl.get("pair_key", ""), pl.get("status", "empty"))
        pg = b_g["h79_preds"][str(q)]
        ho_maps["BM25_giella"][q] = lk(q, pg.get("pair_key", ""), pg.get("status", "empty"))

    for name, src_list in [
        ("mE5_small_perside", perside["me5_perside"]["preds"]),
        ("BGE_M3_dense_perside", perside["bgem3_perside"]["preds_dense"]),
        ("BGE_M3_RRF_perside", perside["bgem3_perside"]["preds_rrf"]),
    ]:
        pm = {int(p["q_idx"]): p for p in src_list}
        ho_maps[name] = {q: lk(q, pm[q].get("pair_key", ""), "ok") for q in h79}
        ho_sc[name] = [(float(pm[q].get("score") or 0.0), ho_maps[name][q]) for q in h79]
        ho_sc_paired[name] = list(ho_sc[name])
        if name == "BGE_M3_RRF_perside":
            top35 = {q for _, q in sorted([(float(pm[q].get("score") or 0.0), q) for q in h79], reverse=True)[:35]}
            ho_maps["BGE_M3_RRF_perside@35"] = {q: (ho_maps[name][q] if q in top35 else None) for q in h79}

    ho_summary = {m: v42.summarize(gm, h79, 79) for m, gm in ho_maps.items()}
    ho_aurc = {m: v42.aurc_full_analysis(sc, 79, 0.40) for m, sc in ho_sc.items()}
    ho_aurc_d2_vs_rrfp = bootstrap_delta_aurc40(ho_sc_paired["D**_hybrid_rrf_guard"], ho_sc_paired["BGE_M3_RRF_perside"], 79, 10000, 2026)

    ho_boot_u = {
        o: v42.bootstrap_delta_u(ho_maps["D**_hybrid_rrf_guard"], ho_maps[o], h79, 0.25, 1.0, 10000, 2026)
        for o in ("B_raw", "B_bi", "D***_preregistered", "BGE_M3_RRF_perside", "BGE_M3_RRF_perside@35")
    }
    ho_ru_nn = {}
    for m in ("D**_hybrid_rrf_guard", "BGE_M3_RRF_perside"):
        sr = v42.summarize(ho_maps[m], ho_ru, len(ho_ru))
        sn = v42.summarize(ho_maps[m], ho_nn, len(ho_nn))
        p_fish = fisher_two_sided(sr["dist"]["0"], sr["n012"] - sr["dist"]["0"], sn["dist"]["0"], sn["n012"] - sn["dist"]["0"])
        ho_ru_nn[m] = {"RU": f"{sr['dist']['0']}/{sr['n012']} ({sr['err0']}%)", "NN": f"{sn['dist']['0']}/{sn['n012']} ({sn['err0']}%)", "fisher_p": p_fish}

    # === 3. Holdout categories D** vs B_bi ===
    hq_cat = {int(q["q_idx"]): q["cat"] for q in hq}
    ho_cat_old = ev42["holdout_clean_excl_ethics"]["by_category"]["2 слова (было пусто)"] if "by_category" in ev42["holdout_clean_excl_ethics"] else None
    cat_empty = [q for q in h79 if hq_cat[q] == "2 слова (было пусто)"]
    ho_empty_cat = {
        "n": len(cat_empty),
        "B_raw": v42.summarize(ho_maps["B_raw"], cat_empty, len(cat_empty)),
        "B_bi": v42.summarize(ho_maps["B_bi"], cat_empty, len(cat_empty)),
        "D**": v42.summarize(ho_maps["D**_hybrid_rrf_guard"], cat_empty, len(cat_empty)),
    }

    # === 4. Recompute ALL 42 McNemar tests (family Holm + global Holm m=42) ===
    rows42 = [dict(r) for r in v54["global_holm_42_strict_all"]]
    pair_map_k60p = {
        "Гибрид / mE5_small_perside@30": ("D**_hybrid_rrf_guard", "mE5_small_perside@30"),
        "Гибрид / BGE_M3_dense_perside@30": ("D**_hybrid_rrf_guard", "BGE_M3_dense_perside@30"),
        "Гибрид / BGE_M3_RRF_perside@30": ("D**_hybrid_rrf_guard", "BGE_M3_RRF_perside@30"),
    }
    pair_map_k60c = {
        "Гибрид / mE5_small_concat@30": ("D**_hybrid_rrf_guard", "mE5_small_concat@30"),
        "Гибрид / BGE_M3_dense_concat@30": ("D**_hybrid_rrf_guard", "BGE_M3_dense_concat@30"),
        "Гибрид / BGE_M3_RRF_concat@30": ("D**_hybrid_rrf_guard", "BGE_M3_RRF_concat@30"),
    }
    pair_map_h79 = {
        "Гибрид / B_raw": ("D**_hybrid_rrf_guard", "B_raw"),
        "Гибрид / B_bi": ("D**_hybrid_rrf_guard", "B_bi"),
        "Гибрид / D***_preregistered": ("D**_hybrid_rrf_guard", "D***_preregistered"),
        "Гибрид / mE5_small_perside": ("D**_hybrid_rrf_guard", "mE5_small_perside"),
        "Гибрид / BGE_M3_dense_perside": ("D**_hybrid_rrf_guard", "BGE_M3_dense_perside"),
        "Гибрид / BGE_M3_RRF_perside": ("D**_hybrid_rrf_guard", "BGE_M3_RRF_perside"),
    }
    for r in rows42:
        fam, pair, met = r["family"], r["pair"], r["metric"]
        if fam == "k60p_m6" and pair in pair_map_k60p:
            a, b = pair_map_k60p[pair]
            res = strict_mc(k60_maps[a], k60_maps[b], k60, met)
            r.update(res)
        elif fam == "k60c_m6" and pair in pair_map_k60c:
            a, b = pair_map_k60c[pair]
            res = strict_mc(k60_maps[a], k60_maps[b], k60, met)
            r.update(res)
        elif fam == "n79_m6" and pair in pair_map_h79:
            a, b = pair_map_h79[pair]
            res = strict_mc(ho_maps[a], ho_maps[b], h79, met)
            r.update(res)

    # Family-level Holm for k60c_m6, k60p_m6, and n79_m6 (grouped by metric for n79_m6!)
    for fam in ("k60c_m6", "k60p_m6"):
        sub = [r for r in rows42 if r["family"] == fam]
        for r, pa in zip(sub, v42.holm_adjust([x["p_raw"] for x in sub])):
            r["p_holm_family"] = pa
    for met in ("err0", "R@1", "R@1 мягк."):
        sub = [r for r in rows42 if r["family"] == "n79_m6" and r["metric"] == met]
        for r, pa in zip(sub, v42.holm_adjust([x["p_raw"] for x in sub])):
            r["p_holm_family"] = pa

    # Global Holm m=42
    adj42 = v42.holm_adjust([r["p_raw"] for r in rows42])
    sig_global = []
    for r, pa in zip(rows42, adj42):
        r["p_holm_global_42_kok35"] = pa
        if pa < 0.05:
            sig_global.append({k: r.get(k) for k in ("family", "pair", "metric", "first_better", "second_better", "skipped_ungraded", "p_raw", "p_holm_family", "p_holm_global_42_kok35")})

    # Extra non-m42 tests: D** vs BGE_M3_RRF_perside@35, D** vs BM25_lemma
    extra_mc = {
        "h79_D2_vs_RRFP35_err0": strict_mc(ho_maps["D**_hybrid_rrf_guard"], ho_maps["BGE_M3_RRF_perside@35"], h79, "err0"),
        "h79_D2_vs_RRFP35_R1_strict": strict_mc(ho_maps["D**_hybrid_rrf_guard"], ho_maps["BGE_M3_RRF_perside@35"], h79, "R1_strict"),
        "h79_D2_vs_RRFP35_R1_lenient": strict_mc(ho_maps["D**_hybrid_rrf_guard"], ho_maps["BGE_M3_RRF_perside@35"], h79, "R1_lenient"),
        "h79_D2_vs_BM25lem_R1_lenient": strict_mc(ho_maps["D**_hybrid_rrf_guard"], ho_maps["BM25_lemma"], h79, "R1_lenient"),
        "h79_D2_grades_on_BM25lem_ungraded": dict(Counter(ho_maps["D**_hybrid_rrf_guard"][q] for q in h79 if ho_maps["BM25_lemma"][q] == "UNGRADED")),
        "k60_D2_vs_BM25lem_R1": strict_mc(k60_maps["D**_hybrid_rrf_guard"], k60_maps["BM25_lemma"], k60, "R1_strict"),
        "k60_D2_vs_BM25lem_R1_lenient": strict_mc(k60_maps["D**_hybrid_rrf_guard"], k60_maps["BM25_lemma"], k60, "R1_lenient"),
        "k60_D2_vs_BM25lem_err0": strict_mc(k60_maps["D**_hybrid_rrf_guard"], k60_maps["BM25_lemma"], k60, "err0"),
    }

    # Verify q=1032 (T18) D** vs D*** status
    t18_check = {
        "D**_q1032": perside["d2_preds"]["1032"],
        "D**_grade_old": uni_old.get((1032, v42.norm_pair(perside["d2_preds"]["1032"]["pair_key"]))),
        "D**_grade_new": ho_maps["D**_hybrid_rrf_guard"][1032],
        "D***_q1032": d3["holdout_80"]["1032"],
    }

    out = {
        "diff_count_vs_old_unified": len(diff_rows),
        "diff_rows": diff_rows,
        "k60_summary": k60_summary,
        "k60_curves_unified": k60_curves,
        "k60_ru_nn_exact": k60_ru_nn,
        "k60_d2_vs_rrfc30_boot_u": k60_d2_vs_rrfc30_boot,
        "k60_aurc40_rrfc_minus_rrfp": k60_aurc_rrfc_vs_rrfp,
        "h79_summary": ho_summary,
        "h79_aurc": {m: {k: v[k] for k in ("aurc_40_excl_pct", "aurc_40_opt_pct", "aurc_40_pess_pct", "aurc_full_excl_pct", "qmark_in_top40", "top_k40_dist")} for m, v in ho_aurc.items()},
        "h79_aurc40_d2_minus_rrfp": ho_aurc_d2_vs_rrfp,
        "h79_boot_u": ho_boot_u,
        "h79_ru_nn": ho_ru_nn,
        "h79_empty_cat": ho_empty_cat,
        "t18_q1032_check": t18_check,
        "mcnemar_42_all": rows42,
        "mcnemar_42_global_sig": sig_global,
        "extra_mc": extra_mc,
    }
    out_p = DATA / "eval_v55_ling35.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== K=60 SUMMARY (v5.5) ===")
    for m in ("D**_hybrid_rrf_guard", "BM25_lemma", "BM25_giella", "mE5_small_concat", "mE5_small_concat@30",
              "BGE_M3_dense_concat", "BGE_M3_RRF_concat", "BGE_M3_RRF_perside", "BGE_M3_RRF_perside@30",
              "mE5_small_perside", "BGE_M3_dense_perside"):
        s = k60_summary[m]
        a40 = k60_curves[m]["aurc_40_excl_pct"] if m in k60_curves else None
        print(f"  {m:24s} | {s['answered']:2d}/{s['n012']:2d} (?={s['qmark']}, ug={s['ungraded']:2d}) | P1s={s['p1_strict']:4.1f} {s['p1_strict_ci']} | err0={s['err0']:4.1f} {s['err0_ci']} | R1s={s['r1_strict']:4.1f} | U={s['U_025_10']} | AURC40={a40}")
    print("K=60 AURC@40% rrfc-rrfp:", k60_aurc_rrfc_vs_rrfp)
    print("K=60 RU/NN:", json.dumps(k60_ru_nn, ensure_ascii=False))
    print("K=60 D** vs RRFc@30 ΔU:", k60_d2_vs_rrfc30_boot)

    print("\n=== HOLDOUT n=79 SUMMARY (v5.5) ===")
    for m in ("B_raw", "B_bi", "BM25_lemma", "BM25_giella", "D**_hybrid_rrf_guard", "D***_preregistered",
              "BGE_M3_RRF_perside", "BGE_M3_RRF_perside@35", "mE5_small_perside", "BGE_M3_dense_perside"):
        s = ho_summary[m]
        a40 = out["h79_aurc"][m]["aurc_40_excl_pct"] if m in out["h79_aurc"] else None
        print(f"  {m:24s} | {s['answered']:2d}/{s['n012']:2d} (?={s['qmark']}, ug={s['ungraded']:2d}) | P1s={s['p1_strict']:4.1f} {s['p1_strict_ci']} | P1l/R1l={s['p1_lenient']:4.1f}/{s['r1_lenient']:4.1f} | err0={s['err0']:4.1f} {s['err0_ci']} | R1s={s['r1_strict']:4.1f} | U={s['U_025_10']} | AURC40={a40}")
    print("h79 AURC@40% d2-rrfp:", ho_aurc_d2_vs_rrfp)
    print("h79 boot ΔU:", json.dumps(ho_boot_u, ensure_ascii=False))
    print("h79 RU/NN:", json.dumps(ho_ru_nn, ensure_ascii=False))
    print("h79 empty cat B_raw/B_bi/D** P1s:", ho_empty_cat["B_raw"]["p1_strict"], ho_empty_cat["B_bi"]["p1_strict"], ho_empty_cat["D**"]["p1_strict"])

    print("\n=== MCNEMAR n79_m6 + k60p_m6 + GLOBAL SIG ===")
    for r in rows42:
        if r["family"] in ("n79_m6", "k60p_m6") or r["p_holm_global_42_kok35"] < 0.05:
            print(f"  {r['family']:8s} | {r['pair']:34s} | {r['metric']:10s} | {r['first_better']:2d}:{r['second_better']:2d} (sk={r.get('skipped_ungraded',0)}) | p={r['p_raw']} | pF={r.get('p_holm_family')} | pG={r['p_holm_global_42_kok35']}")
    print("EXTRA MC:", json.dumps(extra_mc, ensure_ascii=False, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
