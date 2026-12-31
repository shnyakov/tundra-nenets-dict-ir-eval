#!/usr/bin/env python3
"""v5.9.7: добавление 11 подтверждённых первым автором (2026-12-30) оценок
для прежде неразмеченных пар BM25 (леммы) и BM25 (GiellaLT) на K=60 и n=79.
Не изменяет eval_v55_ling35.json; сохраняет отдельный снимок eval_v597_11conf.json.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent
if str(DATA) not in sys.path:
    sys.path.insert(0, str(DATA))

import _оценить_трекБ_v42_draft as v42  # noqa: E402
import _расчёт_v55_kok35 as r55  # noqa: E402


def main() -> None:
    _key1, uni_old, uni, diff_rows = r55.load_unified_plus_kok35()
    conf11 = json.loads((DATA / "confirmed_bm25_giella_11_2026-12-30.json").read_text(encoding="utf-8"))
    for r in conf11:
        q = int(r["q_idx"])
        a, b = r["primary"], r["counterpart"]
        uni[(q, v42.clean_pk(a, b))] = str(r["grade"])
        uni[(q, v42.clean_pk(b, a))] = str(r["grade"])
        uni[(q, v42.norm_pair(f"{a}|||{b}"))] = str(r["grade"])

    perside = json.loads((DATA / "bench_ir_perside.json").read_text(encoding="utf-8"))
    b_l = json.loads((DATA / "_bm25_lemma_preds_v53.json").read_text(encoding="utf-8"))
    b_g = json.loads((DATA / "_bm25_giella_v54.json").read_text(encoding="utf-8"))["self_pref"]
    k60 = sorted(int(k) for k in b_g["k60_preds"].keys())
    h79 = sorted(int(k) for k in b_g["h79_preds"].keys())

    def lk(qid: int, pk: str, st: str = "ok"):
        if st in ("empty", "too_long", "mono_only", "abstain_neg_guard", None, "") or not pk:
            return None
        pn = v42.norm_pair(pk)
        if pn == "|||":
            return None
        a, b = pn.split("|||", 1)
        return uni.get((qid, pn)) or uni.get((qid, v42.clean_pk(b, a))) or "UNGRADED"

    def summarize_map(gmap: dict[int, str | None], n_total: int) -> dict:
        return v42.summarize_grades(gmap, n_total) if hasattr(v42, "summarize_grades") else _fallback_sum(gmap, n_total)

    def _fallback_sum(gmap: dict[int, str | None], n_total: int) -> dict:
        ans = [g for g in gmap.values() if g is not None]
        cnt = Counter(ans)
        g2, g1, g0, gq, gun = cnt["2"], cnt["1"], cnt["0"], cnt["?"], cnt["UNGRADED"]
        n012 = g2 + g1 + g0
        def _wilson(k: int, n: int) -> tuple[float, list[float]]:
            import math
            if n == 0:
                return 0.0, [0.0, 0.0]
            z = 1.959963984540054
            p = k / n
            den = 1.0 + z * z / n
            c = (p + z * z / (2.0 * n)) / den
            h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
            return round(100.0 * p, 1), [round(100.0 * max(0.0, c - h), 1), round(100.0 * min(1.0, c + h), 1)]

        p1_s, p1_ci = _wilson(g2, n012)
        p1_l = round(100.0 * (g2 + g1) / n012, 1) if n012 else 0.0
        err0, err0_ci = _wilson(g0, n012)
        u = None if gun > 0 else round((g2 * 1.0 + g1 * 0.25 - g0 * 1.0) / n_total, 4)
        u_05 = None if gun > 0 else round((g2 * 1.0 + g1 * 0.5 - g0 * 0.5) / n_total, 4)
        u_20 = None if gun > 0 else round((g2 * 1.0 + g1 * 0.25 - g0 * 2.0) / n_total, 4)
        return {
            "n_total": n_total,
            "answered": len(ans),
            "coverage_pct": round(100.0 * len(ans) / n_total, 1),
            "n012": n012,
            "qmark": gq,
            "ungraded": gun,
            "dist": {k: cnt[k] for k in ("2", "1", "0", "?", "UNGRADED") if cnt[k] > 0 or k in ("2", "1", "0", "?")},
            "p1_strict": round(p1_s, 1),
            "p1_strict_ci": [round(x, 1) for x in p1_ci],
            "p1_lenient": p1_l,
            "err0": round(err0, 1),
            "err0_ci": [round(x, 1) for x in err0_ci],
            "r1_strict": round(100.0 * g2 / n_total, 1),
            "r1_lenient": round(100.0 * (g2 + g1) / n_total, 1),
            "U_025_10": u,
            "U_050_05": u_05,
            "U_025_20": u_20,
        }

    def aurc40(scored: list[tuple[float, str]], n_total: int) -> dict:
        ordered = sorted(scored, key=lambda x: -x[0])
        k40 = int(round(0.40 * n_total))
        # Risk-coverage matching _расчёт_v55_kok35.py: cumulative err0 / seen graded (for k=1..min(len, k40))
        errs = 0
        graded = 0
        risks = []
        top_dist = Counter()
        for idx, (_sc, g) in enumerate(ordered[:k40], 1):
            top_dist[g] += 1
            if g in ("0", "1", "2"):
                graded += 1
                if g == "0":
                    errs += 1
            risks.append(errs / graded if graded else 0.0)
        # Trapezoid normalized by k40
        # Match exact eval_v55 convention: integral over [0, 0.40] using step avg
        val = 100.0 * (sum(risks) / k40) if k40 else 0.0
        # Also full over answered
        errs_f, gr_f, rf = 0, 0, []
        for _sc, g in ordered:
            if g in ("0", "1", "2"):
                gr_f += 1
                if g == "0":
                    errs_f += 1
            rf.append(errs_f / gr_f if gr_f else 0.0)
        return {
            "k40": k40,
            "answered": len(ordered),
            "top_k40_dist": dict(top_dist),
            "aurc_40_mean_pct": round(val, 2),
            "aurc_full_mean_pct": round(100.0 * (sum(rf) / len(rf)), 2) if rf else 0.0,
        }

    # Check K=60
    k60_d2 = {q: lk(q, perside["d2_preds"][str(q)].get("pair_key", ""), "ok" if perside["d2_preds"][str(q)].get("status") == "bilingual" and perside["d2_preds"][str(q)].get("pair_key") else "empty") for q in k60}
    k60_lem = {q: lk(q, b_l["k60_preds"][str(q)].get("pair_key", ""), b_l["k60_preds"][str(q)].get("status", "empty")) for q in k60}
    k60_gie = {q: lk(q, b_g["k60_preds"][str(q)].get("pair_key", ""), b_g["k60_preds"][str(q)].get("status", "empty")) for q in k60}

    # Check n=79
    h79_d2 = {q: lk(q, perside["d2_preds"][str(q)].get("pair_key", ""), "ok" if perside["d2_preds"][str(q)].get("status") == "bilingual" and perside["d2_preds"][str(q)].get("pair_key") else "empty") for q in h79}
    h79_lem = {q: lk(q, b_l["h79_preds"][str(q)].get("pair_key", ""), b_l["h79_preds"][str(q)].get("status", "empty")) for q in h79}
    h79_gie = {q: lk(q, b_g["h79_preds"][str(q)].get("pair_key", ""), b_g["h79_preds"][str(q)].get("status", "empty")) for q in h79}

    # AURC check (also validate formula on D** vs eval_v55_kok35!)
    k60_d2_sc = [(float(perside["d2_preds"][str(q)].get("score") or 0.0), k60_d2[q]) for q in k60 if k60_d2[q] is not None]
    k60_lem_sc = [(float(b_l["k60_preds"][str(q)].get("score") or 0.0), k60_lem[q]) for q in k60 if k60_lem[q] is not None]
    k60_gie_sc = [(float(b_g["k60_preds"][str(q)].get("score") or 0.0), k60_gie[q]) for q in k60 if k60_gie[q] is not None]
    h79_d2_sc = [(float(perside["d2_preds"][str(q)].get("score") or 0.0), h79_d2[q]) for q in h79 if h79_d2[q] is not None]
    h79_lem_sc = [(float(b_l["h79_preds"][str(q)].get("score") or 0.0), h79_lem[q]) for q in h79 if h79_lem[q] is not None]
    h79_gie_sc = [(float(b_g["h79_preds"][str(q)].get("score") or 0.0), h79_gie[q]) for q in h79 if h79_gie[q] is not None]

    # Exact eval_v55 trapezoid curve for verification
    def trap_aurc40(scored, n_total):
        items = sorted(scored, key=lambda x: -x[0])
        xs, ys = [0.0], [0.0]
        errs, seen = 0, 0
        for _sc, g in items:
            if g not in ("0", "1", "2"):
                continue
            seen += 1
            if g == "0":
                errs += 1
            xs.append(100.0 * seen / n_total)
            ys.append(100.0 * errs / seen)
        # integrate up to 40.0
        target = 40.0
        area = 0.0
        if xs[-1] < target:
            return {"aurc_40_pct": None, "max_cov": round(xs[-1], 2), "end_err": round(ys[-1], 2)}
        for i in range(1, len(xs)):
            x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
            if x0 >= target:
                break
            if x1 > target:
                yt = y0 + (y1 - y0) * (target - x0) / (x1 - x0)
                area += 0.5 * (y0 + yt) * (target - x0)
                break
            area += 0.5 * (y0 + y1) * (x1 - x0)
        return {"aurc_40_pct": round(area / target, 2), "max_cov": round(xs[-1], 2)}

    out = {
        "confirmed_file": "confirmed_bm25_giella_11_2026-12-30.json",
        "k60": {
            "D**_check": _fallback_sum(k60_d2, 60),
            "BM25_lemma": _fallback_sum(k60_lem, 60),
            "BM25_giella": _fallback_sum(k60_gie, 60),
        },
        "h79": {
            "D**_check": _fallback_sum(h79_d2, 79),
            "BM25_lemma": _fallback_sum(h79_lem, 79),
            "BM25_giella": _fallback_sum(h79_gie, 79),
        },
        "aurc_check": {
            "k60_D2_trap": trap_aurc40(k60_d2_sc, 60),
            "k60_BM25_lemma_trap": trap_aurc40(k60_lem_sc, 60),
            "k60_BM25_giella_trap": trap_aurc40(k60_gie_sc, 60),
            "h79_D2_trap": trap_aurc40(h79_d2_sc, 79),
            "h79_BM25_lemma_trap": trap_aurc40(h79_lem_sc, 79),
            "h79_BM25_giella_trap": trap_aurc40(h79_gie_sc, 79),
        },
        "mcnemar": {
            "k60_D2_vs_BM25giella_R1": r55.strict_mc(k60_d2, k60_gie, k60, "R1_strict"),
            "k60_D2_vs_BM25giella_R1_lenient": r55.strict_mc(k60_d2, k60_gie, k60, "R1_lenient"),
            "k60_D2_vs_BM25giella_err0": r55.strict_mc(k60_d2, k60_gie, k60, "err0"),
            "h79_D2_vs_BM25lem_R1": r55.strict_mc(h79_d2, h79_lem, h79, "R1_strict"),
            "h79_D2_vs_BM25lem_R1_lenient": r55.strict_mc(h79_d2, h79_lem, h79, "R1_lenient"),
            "h79_D2_vs_BM25lem_err0": r55.strict_mc(h79_d2, h79_lem, h79, "err0"),
            "h79_D2_vs_BM25giella_R1": r55.strict_mc(h79_d2, h79_gie, h79, "R1_strict"),
            "h79_D2_vs_BM25giella_R1_lenient": r55.strict_mc(h79_d2, h79_gie, h79, "R1_lenient"),
            "h79_D2_vs_BM25giella_err0": r55.strict_mc(h79_d2, h79_gie, h79, "err0"),
            "h79_BM25lem_vs_BM25giella_R1_lenient": r55.strict_mc(h79_lem, h79_gie, h79, "R1_lenient"),
            "h79_BM25lem_vs_BM25giella_err0": r55.strict_mc(h79_lem, h79_gie, h79, "err0"),
        },
    }
    (DATA / "eval_v597_11conf.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
