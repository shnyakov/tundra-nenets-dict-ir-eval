#!/usr/bin/env python3
"""Полный независимый пересчёт всех замечаний Группы Б для ИУС v5.2 (25.12.2026).

Не изменяет ни один замороженный файл (`stats_v2.json`, `stats_v4.json`,
`eval_trackb_v42_draft.json`, `eval_v45_addendum.json`, `_d2_dev300_frozen.json`).
Сохраняет `eval_v52_revision.json`.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import fisher_exact, norm

DATA = Path(__file__).resolve().parent
SNAP = DATA.parent.parent.parent / "_данные_nenrusdict_2026-12-22"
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
    rng = np.random.default_rng(seed)
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    obs = float(arr.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.sort(arr[idx].mean(axis=1))
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    p_two = float(min(1.0, 2.0 * min(np.mean(means <= 0), np.mean(means >= 0))))
    return {"delta": round(obs, 4), "ci95": [round(lo, 4), round(hi, 4)], "p_boot": round(p_two, 4)}


def log_odds_cluster_did(rows: list[dict], seed: int = 2026, n_boot: int = 4000) -> dict:
    """Кластеризованная по session_hash логистическая регрессия DiD (2w vs 1w) + контрольный p."""
    # X = [1, post, is_2w, post*is_2w, is_nn, is_ru]
    sess_groups: dict[str, list[tuple[int, int, int, int, int]]] = defaultdict(list)
    for r in rows:
        y = 1 if r["is_zero"] else 0
        post = 1 if r["post"] else 0
        w2 = 1 if r["wlen"] == 2 else 0
        nn = 1 if r["lang"] == "nn" else 0
        ru = 1 if r["lang"] == "ru" else 0
        sess_groups[r["sess"]].append((y, post, w2, nn, ru))

    def _fit(arr: np.ndarray) -> np.ndarray:
        y = arr[:, 0]
        X = np.column_stack([
            np.ones(len(arr)),
            arr[:, 1],
            arr[:, 2],
            arr[:, 1] * arr[:, 2],
            arr[:, 3],
            arr[:, 4],
        ])

        def nll(b):
            eta = np.clip(X @ b, -30, 30)
            return float(np.sum(np.logaddexp(0.0, eta) - y * eta) + 1e-6 * np.sum(b * b))

        def grad(b):
            eta = np.clip(X @ b, -30, 30)
            p = 1.0 / (1.0 + np.exp(-eta))
            return X.T @ (p - y) + 2e-6 * b

        res = minimize(nll, np.zeros(6), jac=grad, method="BFGS")
        return res.x

    all_arr = np.array([t for g in sess_groups.values() for t in g], dtype=float)
    beta = _fit(all_arr)
    # Аналитическая сэндвич-дисперсия по кластерам session_hash
    X = np.column_stack([
        np.ones(len(all_arr)),
        all_arr[:, 1],
        all_arr[:, 2],
        all_arr[:, 1] * all_arr[:, 2],
        all_arr[:, 3],
        all_arr[:, 4],
    ])
    y = all_arr[:, 0]
    p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
    W = p * (1.0 - p)
    bread = np.linalg.inv((X * W[:, None]).T @ X + 1e-6 * np.eye(6))
    sess_ids = list(sess_groups.keys())
    meat = np.zeros((6, 6))
    pos = 0
    for sid in sess_ids:
        m = len(sess_groups[sid])
        Xs = X[pos:pos + m]
        rs = (y[pos:pos + m] - p[pos:pos + m])
        u = Xs.T @ rs
        meat += np.outer(u, u)
        pos += m
    G = len(sess_ids)
    N = len(all_arr)
    scale = (G / max(1, G - 1)) * ((N - 1) / max(1, N - 6))
    vcov = scale * bread @ meat @ bread
    se = np.sqrt(np.diag(vcov))
    # Простой кластеризованный сдвиг внутри 2w (post vs pre)
    rows_2w = [r for r in rows if r["wlen"] == 2]
    sg2: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    for r in rows_2w:
        sg2[r["sess"]].append((1 if r["is_zero"] else 0, 1 if r["post"] else 0, 1 if r["lang"] == "nn" else 0, 1 if r["lang"] == "ru" else 0))

    def _fit_2w(arr):
        y2 = arr[:, 0]
        X2 = np.column_stack([np.ones(len(arr)), arr[:, 1], arr[:, 2], arr[:, 3]])
        def nll(b):
            eta = np.clip(X2 @ b, -30, 30)
            return float(np.sum(np.logaddexp(0.0, eta) - y2 * eta) + 1e-6 * np.sum(b * b))
        def grad(b):
            eta = np.clip(X2 @ b, -30, 30)
            p2 = 1.0 / (1.0 + np.exp(-eta))
            return X2.T @ (p2 - y2) + 2e-6 * b
        b = minimize(nll, np.zeros(4), jac=grad, method="BFGS").x
        p2 = 1.0 / (1.0 + np.exp(-np.clip(X2 @ b, -30, 30)))
        W2 = p2 * (1.0 - p2)
        br = np.linalg.inv((X2 * W2[:, None]).T @ X2 + 1e-6 * np.eye(4))
        mt = np.zeros((4, 4))
        ps = 0
        for s in sg2.values():
            mm = len(s)
            u = X2[ps:ps + mm].T @ (y2[ps:ps + mm] - p2[ps:ps + mm])
            mt += np.outer(u, u)
            ps += mm
        G2, N2 = len(sg2), len(arr)
        vc = (G2 / max(1, G2 - 1)) * ((N2 - 1) / max(1, N2 - 4)) * br @ mt @ br
        se2 = np.sqrt(np.diag(vc))
        return b, se2

    arr2 = np.array([t for g in sg2.values() for t in g], dtype=float)
    b2, se2 = _fit_2w(arr2)
    # 2w raw clustered (no language covariate)
    def _raw_2w_stats(arr_sub):
        y2 = arr_sub[:, 0]
        X2 = np.column_stack([np.ones(len(arr_sub)), arr_sub[:, 1]])
        def nll(b):
            eta = np.clip(X2 @ b, -30, 30)
            return float(np.sum(np.logaddexp(0.0, eta) - y2 * eta))
        def grad(b):
            p2 = 1.0 / (1.0 + np.exp(-np.clip(X2 @ b, -30, 30)))
            return X2.T @ (p2 - y2)
        b = minimize(nll, np.zeros(2), jac=grad, method="BFGS").x
        p2 = 1.0 / (1.0 + np.exp(-np.clip(X2 @ b, -30, 30)))
        W2 = p2 * (1.0 - p2)
        br = np.linalg.inv((X2 * W2[:, None]).T @ X2)
        mt = np.zeros((2, 2))
        ps = 0
        for s in sg2.values():
            mm = len(s)
            u = X2[ps:ps + mm].T @ (y2[ps:ps + mm] - p2[ps:ps + mm])
            mt += np.outer(u, u)
            ps += mm
        G2, N2 = len(sg2), len(arr_sub)
        vc = (G2 / max(1, G2 - 1)) * ((N2 - 1) / max(1, N2 - 2)) * br @ mt @ br
        return float(b[1]), float(np.sqrt(vc[1, 1]))

    b2_raw, se2_raw = _raw_2w_stats(arr2)
    z_did = float(beta[3] / se[3])
    p_did = float(2.0 * (1.0 - norm.cdf(abs(z_did))))
    z_2w_adj = float(b2[1] / se2[1])
    p_2w_adj = float(2.0 * (1.0 - norm.cdf(abs(z_2w_adj))))
    z_2w_raw = float(b2_raw / se2_raw)
    p_2w_raw = float(2.0 * (1.0 - norm.cdf(abs(z_2w_raw))))

    # Also compute DiD on probability scale (cluster bootstrap)
    rng = np.random.default_rng(seed)
    pre1 = [r for r in rows if not r["post"] and r["wlen"] == 1]
    post1 = [r for r in rows if r["post"] and r["wlen"] == 1]
    pre2 = [r for r in rows if not r["post"] and r["wlen"] == 2]
    post2 = [r for r in rows if r["post"] and r["wlen"] == 2]
    did_pp_obs = (
        (sum(r["is_zero"] for r in post2) / len(post2) - sum(r["is_zero"] for r in pre2) / len(pre2))
        - (sum(r["is_zero"] for r in post1) / len(post1) - sum(r["is_zero"] for r in pre1) / len(pre1))
    ) * 100.0
    sess_list = list(sess_groups.values())
    Gs = len(sess_list)
    # pre-aggregate per session: [n_pre1, z_pre1, n_post1, z_post1, n_pre2, z_pre2, n_post2, z_post2]
    agg = np.zeros((Gs, 8), dtype=float)
    for gi, g in enumerate(sess_list):
        for yv, pv, w2v, _, _ in g:
            col = 4 * w2v + 2 * pv
            agg[gi, col] += 1
            agg[gi, col + 1] += yv
    boot_did = []
    for _ in range(n_boot):
        s_idx = rng.integers(0, Gs, size=Gs)
        sm = agg[s_idx].sum(axis=0)
        if min(sm[0], sm[2], sm[4], sm[6]) == 0:
            continue
        r1 = sm[3] / sm[2] - sm[1] / sm[0]
        r2 = sm[7] / sm[6] - sm[5] / sm[4]
        boot_did.append((r2 - r1) * 100.0)
    boot_did.sort()

    return {
        "n_events": int(N),
        "n_sessions": int(G),
        "n_2w_sessions": int(len(sg2)),
        "logit_did_coef": round(float(beta[3]), 4),
        "logit_did_se_cluster": round(float(se[3]), 4),
        "logit_did_OR": round(float(math.exp(beta[3])), 3),
        "logit_did_OR_ci95": [round(float(math.exp(beta[3] - 1.96 * se[3])), 3), round(float(math.exp(beta[3] + 1.96 * se[3])), 3)],
        "logit_did_z": round(z_did, 2),
        "logit_did_p": float(f"{p_did:.3e}"),
        "logit_did_nn_coef": round(float(beta[4]), 4),
        "logit_did_ru_coef": round(float(beta[5]), 4),
        "logit_2w_raw_coef": round(b2_raw, 4),
        "logit_2w_raw_OR": round(math.exp(b2_raw), 3),
        "logit_2w_raw_z": round(z_2w_raw, 2),
        "logit_2w_raw_p": float(f"{p_2w_raw:.3e}"),
        "logit_2w_lang_adj_coef": round(float(b2[1]), 4),
        "logit_2w_lang_adj_OR": round(float(math.exp(b2[1])), 3),
        "logit_2w_lang_adj_OR_ci95": [round(float(math.exp(b2[1] - 1.96 * se2[1])), 3), round(float(math.exp(b2[1] + 1.96 * se2[1])), 3)],
        "logit_2w_lang_adj_z": round(z_2w_adj, 2),
        "logit_2w_lang_adj_p": float(f"{p_2w_adj:.3e}"),
        "did_pp_obs": round(did_pp_obs, 1),
        "did_pp_cluster_boot_ci95": [round(float(np.percentile(boot_did, 2.5)), 1), round(float(np.percentile(boot_did, 97.5)), 1)],
    }


def main() -> None:
    key1, unified, _, _ = v42.load_all_grades_with_trackb_draft()
    s2 = json.loads((DATA / "stats_v2.json").read_text(encoding="utf-8"))
    s4 = json.loads((DATA / "stats_v4.json").read_text(encoding="utf-8"))
    abl = json.loads((DATA / "bench_ablation_neural_cpu.json").read_text(encoding="utf-8"))
    ev42 = json.loads((DATA / "eval_trackb_v42_draft.json").read_text(encoding="utf-8"))
    ev45 = json.loads((DATA / "eval_v45_addendum.json").read_text(encoding="utf-8"))
    perside = json.loads((DATA / "bench_ir_perside.json").read_text(encoding="utf-8"))
    e5_concat = json.loads((DATA / "bench_ir_e5_small.json").read_text(encoding="utf-8"))
    bge_concat = json.loads((DATA / "bench_ir_bgem3.json").read_text(encoding="utf-8"))
    ho_meta = json.loads((DATA / "_holdout_queries_v4.json").read_text(encoding="utf-8"))
    chips = json.loads((DATA / "_числа_статьи.json").read_text(encoding="utf-8"))
    d2_frz = json.loads((DATA / "_d2_dev300_frozen.json").read_text(encoding="utf-8"))

    # --- 1. Unbiased HT post-stratified mMiniLM-L12 on ORIGINAL 20/20/15 sample (Cochran n_h - 1) ---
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
    st_orig = s2["E_mMiniLM_strata"]  # strictly 20 / 20 / 15 = 55!
    total_N = len(mm_preds)  # 210
    m_n = len(mm_matched)    # 13 (all grade=2)

    def ht_cochran(target_key: str, matched_k: int) -> dict:
        new_num = 0.0
        var_sum = 0.0
        w_list = [1.0] * m_n
        for nm, _, _ in strata_defs:
            Nh = N_h[nm]
            st = st_orig[nm]
            nh = st["graded"]  # 14, 14, 12 (sum 40)
            kh = st[target_key]
            ph = kh / nh
            new_num += Nh * ph
            wh = Nh / nh
            w_list.extend([wh] * nh)
            # Несмещённая дисперсия Кокрена: N_h^2 * (1 - n_h/N_h) * p_h(1-p_h) / (n_h - 1)
            fpc = 1.0 - nh / Nh
            var_sum += (Nh ** 2) * fpc * ph * (1.0 - ph) / (nh - 1)
        p_comb = (matched_k + new_num) / total_N
        se = math.sqrt(var_sum) / total_N
        n_eff = (sum(w_list) ** 2) / sum(w * w for w in w_list)
        # Также границы Мански с учётом 15/55 неответ ('?')
        low_num = matched_k
        hi_num = matched_k
        var_lo = 0.0
        var_hi = 0.0
        for nm, _, _ in strata_defs:
            Nh = N_h[nm]
            st = st_orig[nm]
            ntot = st["n"]  # 20, 20, 15
            k_lo = st[target_key]
            k_hi = st[target_key] + st["q"]
            p_lo = k_lo / ntot
            p_hi = k_hi / ntot
            low_num += Nh * p_lo
            hi_num += Nh * p_hi
            fpc = 1.0 - ntot / Nh
            var_lo += (Nh ** 2) * fpc * p_lo * (1.0 - p_lo) / (ntot - 1)
            var_hi += (Nh ** 2) * fpc * p_hi * (1.0 - p_hi) / (ntot - 1)
        p_lo_tot = low_num / total_N
        p_hi_tot = hi_num / total_N
        se_lo = math.sqrt(var_lo) / total_N
        se_hi = math.sqrt(var_hi) / total_N
        return {
            "point_pct": round(100.0 * p_comb, 1),
            "se_cochran_pct": round(100.0 * se, 2),
            "ci95_cochran_pct": [round(100.0 * max(0.0, p_comb - 1.959964 * se), 1), round(100.0 * min(1.0, p_comb + 1.959964 * se), 1)],
            "kish_n_eff": round(n_eff, 2),
            "manski_point_pct": [round(100.0 * p_lo_tot, 1), round(100.0 * p_hi_tot, 1)],
            "manski_ci95_outer_pct": [round(100.0 * max(0.0, p_lo_tot - 1.959964 * se_lo), 1), round(100.0 * min(1.0, p_hi_tot + 1.959964 * se_hi), 1)],
        }

    ht_orig = {
        "sample_n": sum(st_orig[nm]["n"] for nm, _, _ in strata_defs),
        "graded_n": sum(st_orig[nm]["graded"] for nm, _, _ in strata_defs),
        "qmark_n": sum(st_orig[nm]["q"] for nm, _, _ in strata_defs),
        "N_h": N_h,
        "matched_13_all_g2": True,
        "P1_strict": ht_cochran("g2", m_n),
        "err0": ht_cochran("g0", 0),
        "previous_v45_contaminated_n60": {
            "P1_strict": ev45["mMiniLM_L12_HT_poststrat"]["P1_strict"],
            "err0": ev45["mMiniLM_L12_HT_poststrat"]["err0"],
        },
    }

    # --- 2. Natural experiment from raw CSV (session-clustered + DiD + exact dates + Wilson CIs) ---
    ev_rows = []
    with open(SNAP / "search-events-since-2026-08-02.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["consent_level"] != "all":
                continue
            dt = r["created_at"][:10]
            wlen = len(r["term"].split())
            ev_rows.append({
                "date": dt,
                "term": r["term"],
                "wlen": wlen,
                "lang": r["language"],
                "is_zero": r["is_zero_result"] == "1",
                "sess": r["session_hash"],
                "post": dt >= "2026-12-07",
            })

    # Verify exact intervention transition date by 2w zero rate per day around Dec 2026
    dec_by_day = defaultdict(lambda: [0, 0])
    for r in ev_rows:
        if r["date"] >= "2026-12-01" and r["wlen"] == 2:
            dec_by_day[r["date"]][0] += 1
            dec_by_day[r["date"]][1] += int(r["is_zero"])
    dec_2w_daily = {d: {"n": v[0], "zero": v[1], "pct": round(100.0 * v[1] / v[0], 1)} for d, v in sorted(dec_by_day.items())}

    pre_dates = sorted({r["date"] for r in ev_rows if not r["post"]})
    post_dates = sorted({r["date"] for r in ev_rows if r["post"]})
    pre_days = (datetime.fromisoformat(pre_dates[-1]) - datetime.fromisoformat(pre_dates[0])).days + 1
    post_days = (datetime.fromisoformat(post_dates[-1]) - datetime.fromisoformat(post_dates[0])).days + 1

    # Language breakdown pre vs post
    lang_pre = Counter(r["lang"] for r in ev_rows if not r["post"])
    lang_post = Counter(r["lang"] for r in ev_rows if r["post"])
    lang_2w_pre = Counter(r["lang"] for r in ev_rows if not r["post"] and r["wlen"] == 2)
    lang_2w_post = Counter(r["lang"] for r in ev_rows if r["post"] and r["wlen"] == 2)

    nat_strata = {}
    for lbl, fn in [
        ("1w", lambda r: r["wlen"] == 1),
        ("2w_all", lambda r: r["wlen"] == 2),
        ("3plus_w", lambda r: r["wlen"] >= 3),
    ]:
        pr = [r for r in ev_rows if not r["post"] and fn(r)]
        po = [r for r in ev_rows if r["post"] and fn(r)]
        kp, np_ = sum(r["is_zero"] for r in pr), len(pr)
        kq, nq_ = sum(r["is_zero"] for r in po), len(po)
        nat_strata[lbl] = {
            "pre_k": kp, "pre_n": np_, "pre_pct": round(100.0 * kp / np_, 1), "pre_ci95": wilson_ci(kp, np_),
            "post_k": kq, "post_n": nq_, "post_pct": round(100.0 * kq / nq_, 1), "post_ci95": wilson_ci(kq, nq_),
        }
    # 2w unique
    pre_u: dict[str, bool] = {}
    post_u: dict[str, bool] = {}
    for r in ev_rows:
        if r["wlen"] == 2:
            t = r["term"].strip().lower()
            if not r["post"]:
                pre_u[t] = pre_u.get(t, False) or r["is_zero"]
            else:
                post_u[t] = post_u.get(t, False) or r["is_zero"]
    kp, np_ = sum(pre_u.values()), len(pre_u)
    kq, nq_ = sum(post_u.values()), len(post_u)
    nat_strata["2w_unique_any_zero"] = {
        "pre_k": kp, "pre_n": np_, "pre_pct": round(100.0 * kp / np_, 1), "pre_ci95": wilson_ci(kp, np_),
        "post_k": kq, "post_n": nq_, "post_pct": round(100.0 * kq / nq_, 1), "post_ci95": wilson_ci(kq, nq_),
    }

    did_12 = log_odds_cluster_did([r for r in ev_rows if r["wlen"] in (1, 2)])
    # Also note exact stats_v2 unique 2w counts (might take first vs any)
    nat_exp = {
        "intervention_date": "2026-12-07",
        "pre_range": [pre_dates[0], pre_dates[-1]],
        "post_range": [post_dates[0], post_dates[-1]],
        "pre_calendar_days": pre_days,
        "post_calendar_days": post_days,
        "lang_pre": dict(lang_pre),
        "lang_post": dict(lang_post),
        "lang_2w_pre": dict(lang_2w_pre),
        "lang_2w_post": dict(lang_2w_post),
        "strata_wilson": nat_strata,
        "did_2w_vs_1w_cluster_robust": did_12,
        "dec_2w_daily": dec_2w_daily,
    }

    # --- 3. Annual 80 zero rows: separating 'Не опознано' (15 rows / 33 freq) ---
    zt = chips["zero_terms_365d"]
    n_rows_tot, n_freq_tot = zt["rows"], zt["sum_freq"]
    unk_r = zt["by_category_rows"]["Не опознано"]
    unk_f = zt["by_category_freq"]["Не опознано"]
    gap_r = zt["by_category_rows"]["Нет в словаре"]
    gap_f = zt["by_category_freq"]["Нет в словаре"]
    zero_bounds = {
        "total_rows": n_rows_tot,
        "total_freq": n_freq_tot,
        "unknown_rows": unk_r,
        "unknown_freq": unk_f,
        "true_gap_known_rows": gap_r,
        "true_gap_known_freq": gap_f,
        "known_only_non_gap_rows": [n_rows_tot - unk_r - gap_r, n_rows_tot - unk_r, round(100.0 * (n_rows_tot - unk_r - gap_r) / (n_rows_tot - unk_r), 1), wilson_ci(n_rows_tot - unk_r - gap_r, n_rows_tot - unk_r)],
        "known_only_non_gap_freq": [n_freq_tot - unk_f - gap_f, n_freq_tot - unk_f, round(100.0 * (n_freq_tot - unk_f - gap_f) / (n_freq_tot - unk_f), 1), wilson_ci(n_freq_tot - unk_f - gap_f, n_freq_tot - unk_f)],
        "gap_pct_bounds_rows": [round(100.0 * gap_r / n_rows_tot, 1), round(100.0 * (gap_r + unk_r) / n_rows_tot, 1)],
        "gap_pct_bounds_freq": [round(100.0 * gap_f / n_freq_tot, 1), round(100.0 * (gap_f + unk_f) / n_freq_tot, 1)],
        "non_gap_pct_bounds_rows": [round(100.0 * (n_rows_tot - gap_r - unk_r) / n_rows_tot, 1), round(100.0 * (n_rows_tot - gap_r) / n_rows_tot, 1)],
        "non_gap_pct_bounds_freq": [round(100.0 * (n_freq_tot - gap_f - unk_f) / n_freq_tot, 1), round(100.0 * (n_freq_tot - gap_f) / n_freq_tot, 1)],
    }

    # --- 4. dev 300 R@1 + BM25/Base_bil + K=60 & holdout category breakdown ---
    def lookup(qid: int, pk: str, status: str = "ok") -> str | None:
        if status in ("empty", "too_long", "mono_only", "abstain_neg_guard", None, "") or not pk:
            return None
        pk_n = v42.norm_pair(pk)
        if pk_n == "|||":
            return None
        return unified.get((qid, pk_n), "UNGRADED")

    dev_qidx = [q["q_idx"] for q in key1["queries"]]
    dev_cat = {q["q_idx"]: q.get("category", "") for q in key1["queries"]}
    dev_r1_from_s4 = {}
    for eng, st in s4["summary_300_r2_wins_audited"].items():
        g2 = st["dist"]["2"]
        g1 = st["dist"]["1"]
        dev_r1_from_s4[eng] = {
            "R1_strict_pct": round(100.0 * g2 / 300.0, 1),
            "R1_strict_ci95": wilson_ci(g2, 300),
            "R1_lenient_pct": round(100.0 * (g2 + g1) / 300.0, 1),
            "g2": g2, "g1": g1, "g0": st["dist"]["0"], "q": st["qmark"],
        }

    # Check if K=60/n=79 BM25 lemma exists anywhere
    has_bm25_holdout = any("bm25" in k.lower() or "c_bm" in k.lower() for k in perside.keys())

    # Holdout n=79 breakdown vs dev 300 by category
    excl = set(ev42["ethics_excluded_holdout_qidx"])
    ho_clean_objs = [q for q in ho_meta["queries"] if q["q_idx"] not in excl]
    clean_ho = [q["q_idx"] for q in ho_clean_objs]
    ho_cat = {q["q_idx"]: q.get("bucket", q.get("category", q.get("stratum", ""))) for q in ho_clean_objs}
    ho_ru = [q["q_idx"] for q in ho_clean_objs if not v42.is_nenets_query(q["query"])]
    ho_nn = [q["q_idx"] for q in ho_clean_objs if v42.is_nenets_query(q["query"])]

    ho_braw = {q: lookup(q, perside["b_raw_holdout"][str(q)].get("pair_key", ""), "ok" if perside["b_raw_holdout"][str(q)].get("status", "empty") != "empty" and perside["b_raw_holdout"][str(q)].get("pair_key") else "empty") for q in clean_ho}
    ho_bbi = {q: lookup(q, perside["b_raw_holdout"][str(q)].get("pair_key", ""), "ok" if perside["b_raw_holdout"][str(q)].get("status") in ("word_example", "translation") and perside["b_raw_holdout"][str(q)].get("pair_key") and (perside["b_raw_holdout"][str(q)].get("counterpart") or "").strip() else "empty") for q in clean_ho}
    ho_d2 = {q: lookup(q, perside["d2_preds"][str(q)].get("pair_key", ""), "ok" if perside["d2_preds"][str(q)].get("status") == "bilingual" and perside["d2_preds"][str(q)].get("pair_key") else "empty") for q in clean_ho}
    ho_rrf_map = {p["q_idx"]: p for p in perside["bgem3_perside"]["preds_rrf"]}
    ho_rrf = {q: lookup(q, ho_rrf_map[q].get("pair_key", ""), "ok") for q in clean_ho}

    def cat_summ(qlist, mp):
        ans = [mp[q] for q in qlist if mp[q] is not None]
        gr = [g for g in ans if g in ("0", "1", "2")]
        g2 = sum(1 for g in gr if g == "2")
        g1 = sum(1 for g in gr if g == "1")
        g0 = sum(1 for g in gr if g == "0")
        return {
            "N": len(qlist), "ans": len(ans), "graded": len(gr),
            "g2": g2, "g1": g1, "g0": g0,
            "P1_strict": round(100.0 * g2 / len(gr), 1) if gr else None,
            "P1_lenient": round(100.0 * (g2 + g1) / len(gr), 1) if gr else None,
            "err0": round(100.0 * g0 / len(gr), 1) if gr else None,
        }

    ho_by_cat = {}
    for b in sorted(set(ho_cat.values())):
        ql = [q for q in clean_ho if ho_cat[q] == b]
        ho_by_cat[b] = {
            "B_raw": cat_summ(ql, ho_braw),
            "B_bi": cat_summ(ql, ho_bbi),
            "D**": cat_summ(ql, ho_d2),
            "BGE_RRF_perside": cat_summ(ql, ho_rrf),
        }

    # --- 5. Fisher exact tests RU vs NN on BOTH K=60 and n=79 ---
    k60_qidx = perside["k60_q_idx"]
    q_txt_all = {q["q_idx"]: q["query"] for q in key1["queries"]}
    k60_ru = [q for q in k60_qidx if not v42.is_nenets_query(q_txt_all[q])]
    k60_nn = [q for q in k60_qidx if v42.is_nenets_query(q_txt_all[q])]

    def fisher_ru_nn(ru_ids, nn_ids, mp):
        ru_g = [mp[q] for q in ru_ids if mp[q] in ("0", "1", "2")]
        nn_g = [mp[q] for q in nn_ids if mp[q] in ("0", "1", "2")]
        ru_e, ru_n = sum(1 for g in ru_g if g == "0"), len(ru_g)
        nn_e, nn_n = sum(1 for g in nn_g if g == "0"), len(nn_g)
        ru_q = sum(1 for q in ru_ids if mp[q] == "?")
        nn_q = sum(1 for q in nn_ids if mp[q] == "?")
        or_, p_f = fisher_exact([[nn_e, nn_n - nn_e], [ru_e, ru_n - ru_e]]) if min(ru_n, nn_n) > 0 else (None, 1.0)
        return {
            "RU": f"{ru_e}/{ru_n}", "RU_pct": round(100.0 * ru_e / ru_n, 1) if ru_n else None, "RU_ci95": wilson_ci(ru_e, ru_n), "RU_q": ru_q,
            "NN": f"{nn_e}/{nn_n}", "NN_pct": round(100.0 * nn_e / nn_n, 1) if nn_n else None, "NN_ci95": wilson_ci(nn_e, nn_n), "NN_q": nn_q,
            "fisher_p": round(float(p_f), 4),
        }

    k60_d2 = {q: lookup(q, perside["d2_preds"][str(q)].get("pair_key", ""), "ok" if perside["d2_preds"][str(q)].get("status") == "bilingual" and perside["d2_preds"][str(q)].get("pair_key") else "empty") for q in k60_qidx}
    k60_rrf_c = {p["q_idx"]: lookup(p["q_idx"], p.get("pair_key", ""), "ok") for p in bge_concat["preds_hybrid_rrf"] if p["q_idx"] in set(k60_qidx)}
    k60_rrf_p = {p["q_idx"]: lookup(p["q_idx"], p.get("pair_key", ""), "ok") for p in perside["bgem3_perside"]["preds_rrf"] if p["q_idx"] in set(k60_qidx)}
    k60_e5_c = {p["q_idx"]: lookup(p["q_idx"], p.get("pair_key", ""), "ok") for p in e5_concat["preds"] if p["q_idx"] in set(k60_qidx)}
    k60_bge_dc = {p["q_idx"]: lookup(p["q_idx"], p.get("pair_key", ""), "ok") for p in bge_concat["preds_dense"] if p["q_idx"] in set(k60_qidx)}

    fisher_tests = {
        "K60_n_ru": len(k60_ru), "K60_n_nn": len(k60_nn),
        "K60": {
            "D**": fisher_ru_nn(k60_ru, k60_nn, k60_d2),
            "BGE_RRF_concat": fisher_ru_nn(k60_ru, k60_nn, k60_rrf_c),
            "BGE_RRF_perside": fisher_ru_nn(k60_ru, k60_nn, k60_rrf_p),
            "mE5_small_concat": fisher_ru_nn(k60_ru, k60_nn, k60_e5_c),
            "BGE_dense_concat": fisher_ru_nn(k60_ru, k60_nn, k60_bge_dc),
        },
        "n79_n_ru": len(ho_ru), "n79_n_nn": len(ho_nn),
        "n79": {
            "B_raw": fisher_ru_nn(ho_ru, ho_nn, ho_braw),
            "B_bi": fisher_ru_nn(ho_ru, ho_nn, ho_bbi),
            "D**": fisher_ru_nn(ho_ru, ho_nn, ho_d2),
            "BGE_RRF_perside": fisher_ru_nn(ho_ru, ho_nn, ho_rrf),
        },
    }

    # --- 6. Holdout n=79 bootstrap ΔU + ΔAURC@40% (no silent None -> 0.0!) ---
    def u_of(g: str | None, u1: float = 0.25, lam: float = 1.0) -> float:
        if g == "2": return 1.0
        if g == "1": return u1
        if g == "0": return -lam
        return 0.0

    ho_du = {
        "D**_minus_B_raw": boot_mean_ci([u_of(ho_d2[q]) - u_of(ho_braw[q]) for q in clean_ho]),
        "D**_minus_B_bi": boot_mean_ci([u_of(ho_d2[q]) - u_of(ho_bbi[q]) for q in clean_ho]),
        "D**_minus_BGE_RRF_full": boot_mean_ci([u_of(ho_d2[q]) - u_of(ho_rrf[q]) for q in clean_ho]),
        "D**_minus_BGE_RRF@35": ev45["holdout_n79_top35_D2_vs_BGE_RRF_perside"]["bootstrap_delta_U_025_10"],
    }

    # Bootstrap ΔAURC@40% skipping None
    def aurc40_boot(items_a, items_b, n_boot=10000, seed=2026):
        rng = random.Random(seed)
        n = len(items_a)
        a_obs = v42.aurc_full_analysis(items_a, n, 0.40)["aurc_40_excl_pct"]
        b_obs = v42.aurc_full_analysis(items_b, n, 0.40)["aurc_40_excl_pct"]
        diffs = []
        skipped = 0
        for _ in range(n_boot):
            idx = [rng.randrange(n) for _ in range(n)]
            aa = v42.aurc_full_analysis([items_a[i] for i in idx], n, 0.40)["aurc_40_excl_pct"]
            bb = v42.aurc_full_analysis([items_b[i] for i in idx], n, 0.40)["aurc_40_excl_pct"]
            if aa is None or bb is None:
                skipped += 1
                continue
            diffs.append(aa - bb)
        diffs.sort()
        return {
            "a_pct": round(a_obs, 2) if a_obs is not None else None,
            "b_pct": round(b_obs, 2) if b_obs is not None else None,
            "delta_pp": round(a_obs - b_obs, 2) if (a_obs is not None and b_obs is not None) else None,
            "ci95_pp": [round(diffs[int(0.025 * len(diffs))], 2), round(diffs[int(0.975 * len(diffs))], 2)],
            "skipped": skipped,
            "p_boot": round(min(1.0, 2.0 * min(sum(1 for d in diffs if d <= 0), sum(1 for d in diffs if d >= 0)) / len(diffs)), 4),
        }

    k60_rc_map = {p["q_idx"]: p for p in bge_concat["preds_hybrid_rrf"]}
    k60_rp_map = {p["q_idx"]: p for p in perside["bgem3_perside"]["preds_rrf"]}
    k60_daurc_clean = aurc40_boot(
        [(float(k60_rc_map[q].get("score") or 0.0), lookup(q, k60_rc_map[q].get("pair_key", ""), "ok")) for q in k60_qidx],
        [(float(k60_rp_map[q].get("score") or 0.0), lookup(q, k60_rp_map[q].get("pair_key", ""), "ok")) for q in k60_qidx],
    )
    ho_d2_sc = [
        (float(perside["d2_preds"][str(q)].get("score") or 0.0), ho_d2[q])
        for q in clean_ho
    ]
    ho_rrf_sc = [
        (float(ho_rrf_map[q].get("score") or 0.0), ho_rrf[q])
        for q in clean_ho
    ]
    n79_daurc_rrf = aurc40_boot(ho_d2_sc, ho_rrf_sc)

    # --- 7. K=60 full Wilson CIs for Table 6a (both full and @30) + exact 1st-better:2nd-better McNemar table ---
    def k60_row_ci(mp, label):
        s = v42.summarize(mp, k60_qidx, 60)
        return label, s

    k60_rows = {}
    for lbl, mp in [
        ("D**", k60_d2),
        ("mE5_concat", k60_e5_c),
        ("BGE_dense_concat", k60_bge_dc),
        ("BGE_RRF_concat", k60_rrf_c),
        ("mE5_perside", {p["q_idx"]: lookup(p["q_idx"], p.get("pair_key", ""), "ok") for p in perside["me5_perside"]["preds"] if p["q_idx"] in set(k60_qidx)}),
        ("BGE_dense_perside", {p["q_idx"]: lookup(p["q_idx"], p.get("pair_key", ""), "ok") for p in perside["bgem3_perside"]["preds_dense"] if p["q_idx"] in set(k60_qidx)}),
        ("BGE_RRF_perside", k60_rrf_p),
    ]:
        k60_rows[lbl] = v42.summarize(mp, k60_qidx, 60)

    # Check K=60 BGE_RRF_perside top-24 '?' count
    k60_rp_top24 = sorted(
        [(float(k60_rp_map[q].get("score") or 0.0), k60_rrf_p[q]) for q in k60_qidx],
        key=lambda x: x[0], reverse=True
    )[:24]
    k60_rp_top24_q = sum(1 for _, g in k60_rp_top24 if g == "?")

    # Unified McNemar inventory (strictly: first_better : second_better!)
    unified_tests = []
    # Family A: dev 300 (m=8) + BM25 cov (separate exploratory)
    bm_cov = ev45["dev300_BM25_lemma_vs_surface_cov"]
    unified_tests.append(("expl", "dev 300", "BM25 леммы / словоформы", "Покрытие", bm_cov["lemma_only"], bm_cov["surface_only"], bm_cov["p_raw"], None))
    for row in s4["mcnemar_300_m8"]:
        unified_tests.append(("dev_m8", "dev 300", f"Гибрид / {row['other']}", row["metric"], row["union_d2_wins"], row["union_other_wins"], row["p_raw_union"], row["p_holm_m8"]))
    # Family B: K=60 concat@30 (m=6)
    for item in ev42["k60_top30_concat_holm_m6"]:
        eng = item["engine"]
        # IMPORTANT: err0 a_only = D** has error & other does not => OTHER is better! Swap for 1st_better : 2nd_better!
        er = item["mcnemar_err0_d2_vs_top30"]
        r1 = item["mcnemar_R1_strict_d2_vs_top30"]
        unified_tests.append(("k60c_m6", "K=60 конк.", f"Гибрид / {eng}@30", "err0", er["b_only"], er["a_only"], er["p_raw"], er["p_holm_m6"]))
        unified_tests.append(("k60c_m6", "K=60 конк.", f"Гибрид / {eng}@30", "R@1", r1["a_only"], r1["b_only"], r1["p_raw"], r1["p_holm_m6"]))
    # Family C: K=60 perside@30 (m=6)
    for item in ev42["k60_top30_perside_holm_m6"]:
        eng = item["engine"]
        er = item["mcnemar_err0_d2_vs_top30"]
        r1 = item["mcnemar_R1_strict_d2_vs_top30"]
        unified_tests.append(("k60p_m6", "K=60 разд.", f"Гибрид / {eng}@30", "err0", er["b_only"], er["a_only"], er["p_raw"], er["p_holm_m6"]))
        unified_tests.append(("k60p_m6", "K=60 разд.", f"Гибрид / {eng}@30", "R@1", r1["a_only"], r1["b_only"], r1["p_raw"], r1["p_holm_m6"]))
    # Family D: n=79 holdout (3x6 = 18)
    hc = ev42["holdout_clean_excl_ethics"]
    for mkey, mlbl, is_err in [("mcnemar_err0", "err0", True), ("mcnemar_R1_strict", "R@1", False), ("mcnemar_R1_lenient", "R@1 мягк.", False)]:
        for row in hc[mkey]:
            b1 = row["b_only"] if is_err else row["a_only"]
            b2 = row["a_only"] if is_err else row["b_only"]
            unified_tests.append(("n79_m6", "n=79", f"Гибрид / {row['vs']}", mlbl, b1, b2, row["p_raw"], row["p_holm"]))
    # Top-35 post-hoc on n=79
    t35 = ev45["holdout_n79_top35_D2_vs_BGE_RRF_perside"]
    unified_tests.append(("n79_t35", "n=79 @35", "Гибрид / BGE-M3 RRF@35", "err0", t35["mcnemar_err0_d2_vs_top35"]["b_only"], t35["mcnemar_err0_d2_vs_top35"]["a_only"], t35["mcnemar_err0_d2_vs_top35"]["p_raw"], None))
    unified_tests.append(("n79_t35", "n=79 @35", "Гибрид / BGE-M3 RRF@35", "R@1", t35["mcnemar_R1_strict_d2_vs_top35"]["a_only"], t35["mcnemar_R1_strict_d2_vs_top35"]["b_only"], t35["mcnemar_R1_strict_d2_vs_top35"]["p_raw"], None))
    unified_tests.append(("n79_t35", "n=79 @35", "Гибрид / BGE-M3 RRF@35", "R@1 мягк.", t35["mcnemar_R1_lenient_d2_vs_top35"]["a_only"], t35["mcnemar_R1_lenient_d2_vs_top35"]["b_only"], t35["mcnemar_R1_lenient_d2_vs_top35"]["p_raw"], None))

    # Global Holm across ALL unified tests (excluding exploratory BM25 coverage or including it!)
    all_p = [t[6] for t in unified_tests]
    all_p_holm = v42.holm_adjust(all_p)
    unified_records = [
        {
            "family": t[0], "split": t[1], "pair": t[2], "metric": t[3],
            "first_better": t[4], "second_better": t[5],
            "p_raw": t[6], "p_holm_family": t[7], "p_holm_global_42": all_p_holm[i],
        }
        for i, t in enumerate(unified_tests)
    ]

    # --- 8. Check exact dev300 D** frozen (8/140) vs stats_v4 (7/136) and q=65 / q=84 / q=275 ---
    d3_dev = ev42["d3_vs_d2_dev300_summary"]
    q_inspect = {}
    for qid in (65, 84, 275, 1032):
        if str(qid) in d2_frz:
            q_inspect[f"dev_{qid}"] = d2_frz[str(qid)]
        if str(qid) in perside["d2_preds"]:
            q_inspect[f"perside_{qid}"] = perside["d2_preds"][str(qid)]

    # --- 9. Also check exact mE5/BGE-M3/mMiniLM linguist 20 disputed zeros ---
    iaa = json.loads((DATA / "iaa_linguist_40.json").read_text(encoding="utf-8"))

    # --- 10. Check audio & doubt counts ---
    rev_api = chips.get("revitalization_api", {})
    ed22 = chips.get("editorial_2026_12_22", {})
    audio_info = {
        "word_audio_rows": chips.get("coverage_latest_2026_12_22", {}).get("audio_recordings_total"),
        "revitalization_api": rev_api,
        "editorial_2026_12_22": ed22,
    }

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mMiniLM_HT_cochran_orig_55": ht_orig,
        "natural_experiment_clustered_did": nat_exp,
        "zero_terms_unknown_bounds": zero_bounds,
        "dev300_R1_from_s4": dev_r1_from_s4,
        "has_bm25_lemma_in_perside_json": has_bm25_holdout,
        "holdout_n79_by_category": ho_by_cat,
        "fisher_ru_nn": fisher_tests,
        "holdout_n79_delta_U": ho_du,
        "k60_delta_aurc40_skip_none": k60_daurc_clean,
        "n79_delta_aurc40_d2_vs_rrf": n79_daurc_rrf,
        "k60_rows_with_ci": k60_rows,
        "k60_bge_rrf_perside_top24_qmark": k60_rp_top24_q,
        "unified_mcnemar_42_first_better": unified_records,
        "d3_vs_d2_dev300_summary": d3_dev,
        "q_inspect": q_inspect,
        "iaa_summary": {k: v for k, v in iaa.items() if k != "disputed_rows"},
        "audio_and_editorial": audio_info,
    }
    (DATA / "eval_v52_revision.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact console summary
    print("=== 1. HT Cochran orig n=55 (20/20/15) ===")
    print(json.dumps(ht_orig, ensure_ascii=False, indent=2))
    print("\n=== 2. Natural exp DiD + cluster-robust ===")
    print("pre:", nat_exp["pre_range"], nat_exp["pre_calendar_days"], "d | post:", nat_exp["post_range"], nat_exp["post_calendar_days"], "d")
    print("lang_pre:", nat_exp["lang_pre"], "| lang_post:", nat_exp["lang_post"])
    print("lang_2w_pre:", nat_exp["lang_2w_pre"], "| lang_2w_post:", nat_exp["lang_2w_post"])
    print("strata:", json.dumps(nat_exp["strata_wilson"], ensure_ascii=False, indent=2))
    print("DiD:", json.dumps(nat_exp["did_2w_vs_1w_cluster_robust"], ensure_ascii=False, indent=2))
    print("\n=== 3. Zero-terms 80 unknown bounds ===")
    print(json.dumps(zero_bounds, ensure_ascii=False))
    print("\n=== 4. Holdout by category ===")
    print(json.dumps(ho_by_cat, ensure_ascii=False, indent=2))
    print("\n=== 5. Fisher RU vs NN ===")
    print(json.dumps(fisher_tests, ensure_ascii=False, indent=2))
    print("\n=== 6. n=79 ΔU & ΔAURC@40% ===")
    print("ΔU:", json.dumps(ho_du, ensure_ascii=False))
    print("K=60 ΔAURC@40%:", json.dumps(k60_daurc_clean, ensure_ascii=False))
    print("n=79 ΔAURC@40%:", json.dumps(n79_daurc_rrf, ensure_ascii=False))
    print("K=60 RRF top-24 '?':", k60_rp_top24_q)
    print("\n=== 7. Key global Holm m=41 checks ===")
    for r in unified_records:
        if r["p_raw"] < 0.05 or r["family"] == "n79_t35" or r["split"] == "n=79":
            print(f"  {r['family']:8s} | {r['split']:10s} | {r['pair']:34s} | {r['metric']:9s} | {r['first_better']:2d}:{r['second_better']:2d} | raw={r['p_raw']:.3g} | fam={r['p_holm_family']} | g41={r['p_holm_global_42']:.4g}")
    print("\n=== 8. d3_vs_d2_dev300_summary ===")
    print(json.dumps(d3_dev, ensure_ascii=False))
    print("Saved ->", DATA / "eval_v52_revision.json")


if __name__ == "__main__":
    main()
