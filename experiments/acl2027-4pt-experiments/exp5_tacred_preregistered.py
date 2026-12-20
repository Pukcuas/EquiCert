#!/usr/bin/env python3
"""Experiment 5: Strictly Pre-Registered Independent Validation on TACRED Revisions.

External benchmark revisions NEVER touched during EquiCert design:
  1. TACRED -> TACREV (Alt, Gabryszak & Hennig, ACL 2020; DFKI-NLP/tacrev)
     - test split (n=15,509, M=49 NLP relation-extraction models, 42 relation classes)
     - dev split  (n=22,631, M=49 NLP relation-extraction models, 42 relation classes)
  2. TACRED -> Re-TACRED (Stoica, Platanios & Poczos, AAAI 2021; gstoica27/Re-TACRED)
     - test split (n=15,509, M=49 models; label corrections + 2,091 real item withdrawals)
     - dev split  (n=22,631, M=49 models; label corrections + real item withdrawals)

Metric: Exact 42-class per-item match accuracy (linear additive metric matching Eq. 1).
All hyperparameters are strictly FROZEN from the primary paper (zero tuning).
"""

import argparse
import csv
import glob
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "acl2027-4pt-experiments" / "external_data"
OUT = ROOT / "acl2027-4pt-experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "acl2027-4pt-experiments"))
sys.path.insert(0, str(ROOT / "foldbench-20261206-frontier"))
import equicert_core as ec
from common import Public, audit
from policies import Archive

# Canonical 4-relation schema rename from TACRED -> Re-TACRED (Stoica et al., AAAI 2021)
RETACRED_RENAME = {
    "org:city_of_headquarters": "org:city_of_branch",
    "org:country_of_headquarters": "org:country_of_branch",
    "org:stateorprovince_of_headquarters": "org:stateorprovince_of_branch",
    "per:alternate_names": "per:identity",
}


def qbc_entropy_order(a, k, tie):
    n, m = a.bits.shape
    x = np.stack([np.unique(row, return_inverse=True)[1] for row in a.groups])
    c = k or max(int(x.max()) + 1, 2)
    p = np.array([np.bincount(row, minlength=c) for row in x], dtype=float) / m
    ent = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-30)), 0.0), axis=1)
    return np.lexsort((tie, (-ent).round(12)))


def sep_cap_of(v, lim):
    aa, yy = v[0].arc, v[1]
    truth = yy.sum(0) > 0
    cnt = 0
    for j in np.flatnonzero(truth):
        defi = 1 - int(aa.lo[:, j].sum())
        gains = np.sort(yy[:, j] - aa.lo[:, j])[::-1]
        if int(gains[:lim].sum()) >= defi:
            cnt += 1
    return cnt


def load_tacred_split(split: str):
    files = sorted(glob.glob(str(EXT / "tacrev" / "results" / f"{split}_results" / "*.jsonl")))
    models = [os.path.basename(f).replace(f"_{split}.jsonl", "") for f in files]
    ids = None
    old_gold = None
    preds = []
    raw_bytes = 0
    for f in files:
        raw_bytes += os.path.getsize(f)
        cur_ids, cur_gold, cur_pred = [], [], []
        with open(f, "r", encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                cur_ids.append(obj["id"])
                cur_gold.append(obj["label_true"])
                cur_pred.append(obj["label_pred"])
        if ids is None:
            ids, old_gold = cur_ids, cur_gold
        else:
            assert cur_ids == ids
            assert cur_gold == old_gold
        preds.append(cur_pred)
    return ids, old_gold, preds, models, raw_bytes


def build_board(ids, old_gold, preds, new_gold, keep_mask, has_withdrawals: bool,
                map_pred_fn=None, margin: int = 10):
    n = len(ids)
    M = len(preds)
    # Build canonical integer group IDs per row from predicted relation strings
    groups = np.zeros((n, M), dtype="i4")
    old = np.zeros((n, M), dtype="i4")
    new = np.zeros((n, M), dtype="i4")
    keep = np.asarray(keep_mask, dtype=bool)
    uniq_total = 0
    for i in range(n):
        og = old_gold[i]
        ng = new_gold[i]
        seen = {}
        for m in range(M):
            p_raw = preds[m][i]
            p_cmp = map_pred_fn(p_raw) if map_pred_fn else p_raw
            if p_raw not in seen:
                seen[p_raw] = len(seen)
            groups[i, m] = seen[p_raw]
            old[i, m] = 1 if p_raw == og else 0
            new[i, m] = (1 if p_cmp == ng else 0) if keep[i] else 0
        uniq_total += len(seen)

    # Verify determinism: equal raw predictions -> equal revised grades on kept rows
    det_viol = 0
    for i in range(n):
        if not keep[i]:
            continue
        mp = {}
        for m in range(M):
            g = int(groups[i, m])
            r = int(new[i, m])
            if g in mp and mp[g] != r:
                det_viol += 1
            mp[g] = r
    assert det_viol == 0, f"Determinism violation: {det_viol}"

    left, right = audit.pairs(old, margin)
    diff = old[:, left] - old[:, right]
    eq = groups[:, left] == groups[:, right]
    lo = np.where(eq, -margin, -1000 - margin).astype("i4")
    hi = np.where(eq, 0 if has_withdrawals else -margin, 1000 - margin).astype("i4")
    arc = Archive(old, ~eq, diff, 1000 * diff - margin, lo, hi, groups, left, right)
    val = (1000 * (new[:, left] - new[:, right]) - margin) * keep[:, None]
    assert np.all(lo <= val) and np.all(val <= hi)
    pub = Public(arc, np.zeros_like(old), np.ones_like(old), has_withdrawals, margin)
    v = (pub, val, new, keep)

    # Exact bit cost for One-flag and Full equality (k=42, single_old=True)
    # Note: for M=49, number(n, 0, limit) fits easily in Python arbitrary-precision int
    single = np.ones(n, dtype=bool)
    full_bits = sum(w for _, _, _, _, w in ec.layout(old, 42, single, "full"))
    onef_bits = sum(w for _, _, _, _, w in ec.layout(old, 42, single, "unanimous"))
    # Plaintext gold exposure rate if named canonical answers are published alongside old scores
    gold_leak_rows = int((old.sum(1) >= 1).sum())
    meta = dict(
        n=n, M=M,
        mean_uniq=round(uniq_total / n, 2),
        dedup_saving_pct=round(100.0 * (1.0 - (uniq_total / (n * M))), 1),
        gold_leak_rows=gold_leak_rows,
        gold_leak_pct=round(100.0 * gold_leak_rows / n, 1),
        withdrawn=int((~keep).sum()),
        withdrawn_pct=round(100.0 * int((~keep).sum()) / n, 2),
        eligible=len(left),
        flips=int((val.sum(0) > 0).sum()) if len(left) else 0,
        det_viol=det_viol,
        oneflag_bits=onef_bits,
        oneflag_bytes=(onef_bits + 7) // 8,
        full_bits=full_bits,
        full_bytes=(full_bits + 7) // 8,
    )
    return v, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--splits", default="test,dev")
    ap.add_argument("--budgets", default="25,50,75")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    budgets = [int(x) for x in args.budgets.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]

    panels = []
    for split in splits:
        ids, old_gold, preds, models, raw_bytes = load_tacred_split(split)
        # 1. TACREV (Alt et al., ACL 2020)
        patch_list = json.load(open(EXT / "tacrev" / "patch" / f"{split}_patch.json"))
        patch_map = {x["id"]: x["relation"] for x in patch_list}
        tacrev_gold = [patch_map.get(ids[i], old_gold[i]) for i in range(len(ids))]
        changed_tr = sum(1 for i in range(len(ids)) if tacrev_gold[i] != old_gold[i])
        # Verify same 42-label taxonomy
        assert set(tacrev_gold).issubset(set(old_gold)), "TACREV introduced unseen label!"
        v_tr, m_tr = build_board(ids, old_gold, preds, tacrev_gold, [True] * len(ids),
                                 has_withdrawals=True, map_pred_fn=None, margin=10)
        m_tr["panel"] = f"tacrev-{split}"
        m_tr["changed"] = changed_tr
        m_tr["changed_pct"] = round(100.0 * changed_tr / len(ids), 2)
        m_tr["raw_jsonl_bytes"] = raw_bytes
        panels.append((f"tacrev-{split}", v_tr, m_tr))

        # 2. Re-TACRED (Stoica et al., AAAI 2021) with canonical 4-label rename map
        ret_map = json.load(open(EXT / "retacred" / f"{split}_id2label.json"))
        keep_ret = [ids[i] in ret_map for i in range(len(ids))]
        ret_gold = [ret_map.get(ids[i], None) for i in range(len(ids))]
        changed_ret = sum(1 for i in range(len(ids)) if keep_ret[i] and ret_gold[i] != RETACRED_RENAME.get(old_gold[i], old_gold[i]))
        v_re, m_re = build_board(ids, old_gold, preds, ret_gold, keep_ret,
                                 has_withdrawals=True,
                                 map_pred_fn=lambda s: RETACRED_RENAME.get(s, s),
                                 margin=10)
        m_re["panel"] = f"retacred-{split}"
        m_re["changed"] = changed_ret
        m_re["changed_pct"] = round(100.0 * changed_ret / len(ids), 2)
        m_re["raw_jsonl_bytes"] = raw_bytes
        panels.append((f"retacred-{split}", v_re, m_re))

    print("=== PRE-REGISTERED TACRED REVISION AUDIT (margin=10, strict >1pp) ===")
    for name, v, m in panels:
        print(f"  {name:15s}: n={m['n']:5d} M={m['M']} elig={m['eligible']:4d} F={m['flips']:3d} "
              f"chg={m['changed']:4d}({m['changed_pct']:5.2f}%) wdr={m['withdrawn']:4d}({m['withdrawn_pct']:5.2f}%) "
              f"uniq={m['mean_uniq']:.2f} dedup={m['dedup_saving_pct']}% leak={m['gold_leak_pct']}% "
              f"fullB={m['full_bytes']:,d} onefB={m['oneflag_bytes']:,d} rawMB={m['raw_jsonl_bytes']/1e6:.1f}")
        for bpct in budgets:
            lim = (m["n"] * bpct + 99) // 100
            vb = ec.from_groups(v, np.arange(m["n"] * m["M"], dtype="i4").reshape(m["n"], m["M"]))
            sep_b = sep_cap_of(vb, lim)
            sep_e = sep_cap_of(v, lim)
            print(f"    b={bpct:2d}% (paid={lim:5d}): SepB*={sep_b:3d} / {m['flips']:3d} | SepE*={sep_e:3d} / {m['flips']:3d}")

    if args.audit_only:
        return

    rows_out = []
    for name, v, m in panels:
        run_budgets = [50] if m["flips"] == 0 else budgets
        print(f"\n=== RUNNING FROZEN EVALUATION ON {name} (n={m['n']}, M={m['M']}, elig={m['eligible']}, F={m['flips']}) ===", flush=True)
        pub = v[0]
        a = pub.arc
        n, M = a.bits.shape
        single = np.ones(n, dtype=bool)
        v_scores = ec.from_groups(v, np.arange(n * M, dtype="i4").reshape(n, M))
        v_onef = ec.build_tier_view(v, 42, single, "unanimous")

        for bpct in run_budgets:
            lim = (n * bpct + 99) // 100
            sep_b = sep_cap_of(v_scores, lim)
            sep_e = sep_cap_of(v, lim)
            sep_f = sep_cap_of(v_onef, lim)
            res = {}
            t0 = time.time()
            for mn in ("full", "simple", "oneflag", "scores", "qbc_ent", "qbc_mar", "answers", "uniform"):
                ys, decs, fps, fns = [], [], [], []
                for sd in seeds:
                    tie = ec.audit.priority(name, sd, n)
                    if mn == "full":
                        ids_sel = ec.run_planner(v, tie, lim)
                        ev = ec.eval_schedule(v, ids_sel)
                    elif mn == "simple":
                        # EquiCert-Simple (Algorithm 2): zero tuned constants
                        # Use pool_k=None (no truncation) exactly as Algorithm 2
                        ids_sel = ec.run_planner(v, tie, lim, pool_k=None, def_exp=1.0, cost_exp=1.0,
                                                 bonus=1.0, simple_prior=True, simple_blend=True,
                                                 tie_blend=0.0, prob_shift=0.0, excess_floor=0.0)
                        ev = ec.eval_schedule(v, ids_sel)
                    elif mn == "oneflag":
                        ids_sel = ec.run_planner(v_onef, tie, lim)
                        ev = ec.eval_schedule(v_onef, ids_sel)
                    elif mn == "scores":
                        ids_sel = ec.run_planner(v_scores, tie, lim)
                        ev = ec.eval_schedule(v_scores, ids_sel)
                    elif mn == "qbc_ent":
                        ids_sel = qbc_entropy_order(a, 42, tie)[:lim]
                        ev = ec.eval_schedule(v, ids_sel)
                    elif mn == "qbc_mar":
                        ids_sel = ec.qbc_margin_order(a, 42, tie)[:lim]
                        ev = ec.eval_schedule(v, ids_sel)
                    elif mn == "answers":
                        ids_sel = ec.answers_order(a, tie)[:lim]
                        ev = ec.eval_schedule(v, ids_sel)
                    else:
                        ids_sel = np.argsort(tie)[:lim]
                        ev = ec.eval_schedule(v, ids_sel)
                    ys.append(ev["yes"])
                    decs.append(ev["decided"])
                    fps.append(ev["fp"])
                    fns.append(ev["fn"])
                assert sum(fps) == 0 and sum(fns) == 0
                res[mn] = round(float(np.mean(ys)), 2)
                res[mn + "_sd"] = round(float(np.std(ys, ddof=1)) if len(ys) > 1 else 0.0, 2)
                res[mn + "_dec"] = round(float(np.mean(decs)), 1)
            dt = time.time() - t0
            row = dict(**m, budget_pct=bpct, paid=lim, sep_b=sep_b, sep_f=sep_f, sep_e=sep_e, **res)
            rows_out.append(row)
            print(f"  b={bpct:2d}% (SepB={sep_b:3d}, SepF={sep_f:3d}, SepE={sep_e:3d}) [{dt:.1f}s] | "
                  f"Full={res['full']:5.1f}({res['full_dec']:5.1f}) Simp={res['simple']:5.1f}({res['simple_dec']:5.1f}) "
                  f"1-flg={res['oneflag']:5.1f}({res['oneflag_dec']:5.1f}) Sc={res['scores']:5.1f}({res['scores_dec']:5.1f}) | "
                  f"QBC-E={res['qbc_ent']:5.1f} QBC-M={res['qbc_mar']:5.1f} Ans={res['answers']:5.1f} Unif={res['uniform']:4.1f}",
                  flush=True)

    if rows_out:
        sfx = f"_{args.tag}" if args.tag else ""
        out_csv = OUT / f"exp5_tacred_preregistered{sfx}.csv"
        with out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
        out_json = OUT / f"exp5_tacred_preregistered{sfx}.json"
        out_json.write_text(json.dumps(rows_out, indent=2))
        print(f"\nSaved -> {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()
