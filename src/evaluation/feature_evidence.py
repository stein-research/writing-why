"""Feature evidence: each earlier word's exact share of the last hidden state, read out by the model's own readout.

BEW is exact for the held polynomial F, but F falls away from P off the input, mostly through the readout's held
scale |u|, and BEW agrees poorly with deletions (Spearman 0.21 on 16 passes). Here only the hidden normalisers are
held: the last hidden state h_i before the readout (the paper's u; softmax: before the final LayerNorm) is then a
polynomial, each word gets an exact share of it, and the shares are read out by the model's own readout R, every
normaliser of the readout recomputed.

Per position i (the 300 copy positions of Table 3), the model's own predicted word y, its real single deletions
(every normaliser recomputed: the target), each method predicts the drop of s = P(y) (- 1/V for Born) when context
word t is deleted:
  bew        Born: BEW, integrated gradients of the held F (every normaliser held), Gauss-Legendre (--bew-nodes);
             the drop predicted is e_t
  held_del   Born: F(a) - F_held(a \\ t), every normaliser held (residual reuse in the held polynomial)
  feat_del   Born: P(a) - R(h_held(a \\ t)), hidden normalisers held, the readout real (residual reuse in features)
  feat_ig    exact feature evidence: e^h_t = a_t int_0^1 dh/da_t d alpha along BEW's path (Born: hidden normalisers
             held, so h is a polynomial of degree model.degree() / readout degree, integrated exactly with
             --feat-nodes Gauss-Legendre nodes; softmax: over one gate per word field, not a polynomial, its gap
             reported); gaps are relative to max |h(a) - h(a_q)| (|h| is ~1e9 on the Born models); sum_t e^h_t = h(a) - h(a_q). Drop predicted: P(a) - R(h(a) - e^h_t)
  feat_lin   first order of feat_ig: grad_h R . e^h_t (additive in P)
  p_ig       integrated gradients of the real P (Born: over the amplitudes, every normaliser recomputed, --pig-nodes;
             softmax: over the gates), as held_path.py; not exact, its gap reported
  feat_gxi   control for feat_ig: a_t dh/da_t at the input only, times one scalar per position that fits their sum to
             h(a) - h(a_q) (least squares), read out as feat_ig
  feat_gxi_lin  its first order, grad_h R . a_t dh/da_t (gradient x input with the hidden normalisers held)
  p_gxi      Born: gradient x input of the real P, every normaliser recomputed
  p_gxi_resc  p_gxi times one scalar per position, so that it sums to P(a) - lim P(alpha -> 0+), p_ig's total
Measures per position, medians (bootstrap 95 %) over positions:
  rho        Spearman correlation of the predicted with the real drops over the context words (rho_LOO)
  rr         relative risk: sum (pred - real)^2 / sum (real - mean real)^2 (< 1: better than a constant)
  top1       the method's first word is the real leave-one-out's first
  flip1      deleting the method's first word changes the prediction; copied: its first word is the copied word
  topk       the share of the two deciding words (j, j + 1) among its first two (Table 3's in top 2)
  bottom5    deleting its five lowest-ranked words together changes the prediction (lower is better)
  grow8      top-8 words by real drop deleted together: predicted / real drop (feat_ig: R(h - sum e^h); bew, feat_lin:
             the sum of shares; held_del, feat_del: the held model at a \\ S)
Float64. No training.

    python src/evaluation/feature_evidence.py [--seed 0] [--n 300] [--models born16 plain softmax]
Writes results/feature_evidence_s<seed>.json.
"""
import argparse
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import evidence as E  # noqa: E402
import tasks  # noqa: E402
from models import Frozen, build  # noqa: E402

SRC = "results"
TAGS = {"born16": "words_born-therm16p2_s{}", "plain": "words_born-p2r16_s{}", "softmax": "words_softmax-w96_lr0.02w_s{}"}

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=300)
p.add_argument("--models", nargs="+", default=list(TAGS))
p.add_argument("--bew-nodes", type=int, default=128, help="100 nodes reproduce every 16-pass share to 1e-11")
p.add_argument("--feat-nodes", type=int, default=0, help="0: exact for Born (degree / 2 + 1), 512 for softmax (relative gap ~1e-3)")
p.add_argument("--seed", type=int, default=0, help="the paper's seeds 0-2 (the positions are the same)")
p.add_argument("--pig-nodes", type=int, default=512, help="Born: integrated gradients of the real P; 0 skips it")
p.add_argument("--out", default="")
args = p.parse_args()
TAGS = {k: v.format(args.seed) for k, v in TAGS.items()}
args.out = args.out or f"results/feature_evidence_s{args.seed}.json"
dev = "cuda" if torch.cuda.is_available() else "cpu"

d = tasks.get("tinywords", n_train=10)
xt, V = d["x_test"].astype(np.int64), d["vocab"]
pos_rows = json.load(open(f"{SRC}/words_born-therm16p2_s0_word_evidence.json"))["rows"][: args.n]


def load(tag):
    run = json.load(open(f"{SRC}/{tag}.json"))
    m = build(run["model"], V, xt.shape[1])
    m.load_state_dict(torch.load(f"{SRC}/{tag}.pt", map_location="cpu"))
    return m.double().to(dev).eval()


class Replay:
    """Replay the first `upto` recorded normalisers (repeated to the batch), recompute any later one."""
    def __init__(self, vals, upto):
        self.vals, self.upto, self.i = vals, upto, 0

    def __call__(self, v):
        idx = self.i
        self.i += 1
        if idx >= self.upto:
            return v
        w = self.vals[idx]
        return w.expand((v.shape[0],) + tuple(w.shape[1:])) if w.shape[0] != v.shape[0] else w


def nodes01(n):
    t, w = np.polynomial.legendre.leggauss(n)
    return (t + 1) / 2, w / 2


# ----------------------------------------------------------------------------------------------- Born pieces
def born_setup(model, ids, i):
    """Recorded normalisers of the full input; the number of them inside hidden()."""
    a0 = model.amplitudes(ids)
    fz = Frozen()
    with torch.no_grad():
        model.hidden(ids, a0, fz)
    n_hidden = len(fz.values)
    fz = Frozen()
    with torch.no_grad():
        model.numerators(ids, a0, fz, at=torch.tensor([i], device=dev))
    return a0, fz.values, n_hidden


def born_h(model, ids, amp, vals, n_hidden, i):
    """h at position i [B, d] for amplitudes [B, L], hidden normalisers held."""
    h, _ = model.hidden(ids.expand(amp.shape[0], -1), amp, Replay(vals, n_hidden))
    return h[:, i]


def born_readout(model, ids, h, i, y):
    """s = P(y) - 1/V from h at position i [B, d], every readout normaliser (|u|, scale, Z) recomputed."""
    B = h.shape[0]
    H = torch.zeros(B, i + 1, h.shape[-1], dtype=h.dtype, device=h.device)
    H = H.index_copy(1, torch.tensor([i], device=dev), h[:, None])
    orig = model.hidden
    try:
        model.hidden = lambda ids_, amp_, frozen=None, scores=None: (H, lambda v: v)
        num, z = model.numerators(ids.expand(B, -1), None, at=torch.tensor([i], device=dev))
    finally:
        model.hidden = orig
    return num[:, 0, y] / (z[:, 0] + 1e-300)


def born_F_held(model, ids, amp, vals, i, y):
    """The held F = P(y) - 1/V with every normaliser held, for amplitudes [B, L]."""
    num, z = model.numerators(ids.expand(amp.shape[0], -1), amp, Replay(vals, len(vals)), at=torch.tensor([i], device=dev))
    return num[:, 0, y] / (z[:, 0] + 1e-300)


def born_real(model, ids, keep, i, y):
    amp = model.amplitudes(ids).expand(keep.shape[0], -1) * keep.to(torch.float64)
    num, z = model.numerators(ids.expand(keep.shape[0], -1), amp, at=torch.tensor([i], device=dev))
    pr = num[:, 0] / (z[:, 0, None] + 1e-300)
    return pr[:, y], pr.argmax(-1)


def ig_vec(f, a0, i, n_nodes, start_alpha=0.0):
    """Integrated gradients of a vector function f(amp [K, L]) -> [K, d] along (alpha a_<i, a_i): [L, d] (rows t < i),
    and the path's end values f(a), f(a_q)."""
    ts, ws = nodes01(n_nodes)
    L = a0.shape[-1]
    ctx = (torch.arange(L, device=dev) < i).to(a0.dtype)
    total = 0
    for c in range(0, n_nodes, 32):
        t = torch.as_tensor(ts[c:c + 32], device=dev, dtype=a0.dtype)
        w = torch.as_tensor(ws[c:c + 32], device=dev, dtype=a0.dtype)
        amp = (a0 * (t[:, None] * ctx + (1 - ctx))).detach().requires_grad_(True)     # [K, L]
        out = f(amp)                                                                   # [K, d]
        J = torch.stack([torch.autograd.grad(out[:, k].sum(), amp, retain_graph=k < out.shape[1] - 1)[0]
                         for k in range(out.shape[1])], -1)                            # [K, L, d]
        total = total + torch.einsum("k,kld->ld", w, J)
    with torch.no_grad():
        end = f(a0)[0]
        start = f(a0 * (start_alpha * ctx + (1 - ctx)))[0]
    return (a0[0, :, None] * ctx[:, None] * total).detach(), end, start


def gxi_vec(f, a0, i):
    """Gradient x input of a vector function at the input: a_t df/da_t [L, d], rows t < i."""
    amp = a0.detach().clone().requires_grad_(True)
    out = f(amp)
    J = torch.stack([torch.autograd.grad(out[0, k], amp, retain_graph=k < out.shape[1] - 1)[0][0]
                     for k in range(out.shape[1])], -1)
    ctx = (torch.arange(a0.shape[-1], device=dev) < i).to(a0.dtype)
    return ((a0[0] * ctx)[:, None] * J).detach()


_t = [0.0]


def tick():
    if dev == "cuda":
        torch.cuda.synchronize()
    _t[0] = time.perf_counter()


def tock():
    if dev == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - _t[0]


# --------------------------------------------------------------------------------------------- softmax pieces
def soft_h(model, x, i, keep=None):
    L = x.shape[1]
    allowed = torch.tril(torch.ones(L, L, dtype=torch.bool, device=dev)).expand(x.shape[0], L, L)
    if keep is not None:
        x = x * keep[..., None].to(x.dtype)
        allowed = (allowed & keep[:, None, :]) | torch.eye(L, dtype=torch.bool, device=dev)
    h = x
    for b in model.blocks:
        h, _ = b(h, allowed)
    return h[:, i]


def soft_readout(model, h, y):
    return torch.softmax(model.head(model.ln(h)), -1)[:, y]


# ------------------------------------------------------------------------------------------------- measures
def measures(pred, real, flips, j, grow_pred, grow_real, flips_without):
    pred, real = np.asarray(pred, float), np.asarray(real, float)
    o = int(np.argmax(pred))
    order = np.argsort(-pred, kind="stable")
    return dict(rho=float(spearmanr(pred, real)[0]),
                rr=float(((pred - real) ** 2).sum() / max(((real - real.mean()) ** 2).sum(), 1e-300)),
                top1=bool(o == int(np.argmax(real))), flip1=bool(flips[o]), copied=bool(o == j + 1),
                topk=len(set(order[:2].tolist()) & {j, j + 1}) / 2, bottom5=flips_without(order[-5:].tolist()),
                grow8=float(grow_pred / grow_real) if abs(grow_real) > 1e-12 else float("nan"))


def boot_median(v, rng=np.random.default_rng(0)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    m = np.median(v[rng.integers(0, len(v), (2000, len(v)))], 1)
    return [float(np.median(v)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_mean(v, rng=np.random.default_rng(0)):
    v = np.asarray(v, float)
    m = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


summary, out_rows = {}, []
for name in args.models:
    model = load(TAGS[name])
    t0 = time.time()
    per = []
    for n, rw in enumerate(pos_rows):
        r, i, j = rw["window"], rw["i"], rw["j"]
        ids = torch.tensor(xt[r:r + 1, :i + 1], device=dev)
        single = ~torch.eye(i + 1, dtype=torch.bool, device=dev)[:i]
        full = torch.ones(1, i + 1, dtype=torch.bool, device=dev)
        res = dict(window=r, i=i, j=j)
        if model.family == "B":
            with torch.no_grad():
                amp0 = model.amplitudes(ids)
                num, z = model.numerators(ids, amp0, at=torch.tensor([i], device=dev))
                y = int((num[0, 0] / z[0, 0]).argmax())
                s_full, _ = born_real(model, ids, full, i, y)
                s_del, p_del = born_real(model, ids, single, i, y)
            real = (s_full - s_del).cpu().numpy()
            flips = (p_del != y).cpu().numpy()
            grow = torch.argsort(torch.as_tensor(real), descending=True)[: min(8, i)].tolist()
            kS = full.clone()
            kS[0, grow] = False
            with torch.no_grad():
                g_real = float(s_full - born_real(model, ids, kS, i, y)[0])
            a0, vals, n_hidden = born_setup(model, ids, i)
            amp_del = a0.expand(i, -1) * single.to(a0.dtype)
            amp_S = a0 * kS.to(a0.dtype)
            preds = {}
            # bew: the paper's evidence (held F, every normaliser held)
            ev, full_F, base_F = E.born(model, ids, torch.tensor([i], device=dev), torch.tensor([[y]], device=dev),
                                        n_nodes=args.bew_nodes, k=32)
            e = ev[0, 0, :i].detach().cpu().numpy()
            res["bew_gap"] = float(abs(e.sum() - float(full_F - base_F)))
            preds["bew"] = (e, e[grow].sum())
            with torch.no_grad():
                F0 = born_F_held(model, ids, a0, vals, i, y)
                Fd = born_F_held(model, ids, amp_del, vals, i, y)
                FS = born_F_held(model, ids, amp_S, vals, i, y)
            preds["held_del"] = ((F0 - Fd).cpu().numpy(), float(F0 - FS))
            # features: h with the hidden normalisers held; the real readout
            with torch.no_grad():
                hd = born_h(model, ids, amp_del, vals, n_hidden, i)
                hS = born_h(model, ids, amp_S, vals, n_hidden, i)
                R0 = born_readout(model, ids, born_h(model, ids, a0, vals, n_hidden, i), i, y)
                res["readout_check"] = float(abs(R0 - s_full))
                preds["feat_del"] = ((R0 - born_readout(model, ids, hd, i, y)).cpu().numpy(),
                                     float(R0 - born_readout(model, ids, hS, i, y)))
            deg_h = model.degree() // ((4 if model.pair else 2) * max(1, getattr(model, "thermal", 0)))
            nf = args.feat_nodes or math.ceil(deg_h / 2) + 1
            hf = lambda a: born_h(model, ids, a, vals, n_hidden, i)
            tick()
            eh, h_end, h_start = ig_vec(hf, a0, i, nf)
            res["feat_seconds"] = tock()
            tick()
            gh = gxi_vec(hf, a0, i)
            res["feat_gxi_seconds"] = tock()
            res["feat_gap"] = float((eh.sum(0) - (h_end - h_start)).abs().max() / (h_end - h_start).abs().max())   # relative: |h| ~ 1e9 on Born
            res["feat_nodes"] = nf
            read = lambda h: born_readout(model, ids, h, i, y)
            # p_ig: integrated gradients of the real P (every normaliser recomputed; not a polynomial),
            # as held_path.py; the real P jumps at alpha = 0, so its gap is taken against alpha -> 0+ (1e-12)
            def real_s(a):
                num_, z_ = model.numerators(ids.expand(a.shape[0], -1), a, at=torch.tensor([i], device=dev))
                return (num_[:, 0, y] / (z_[:, 0] + 1e-300))[:, None]
            if args.pig_nodes:
                ep, p_end, p_start = ig_vec(real_s, a0, i, args.pig_nodes, start_alpha=1e-12)
                e = ep[:i, 0].cpu().numpy()
                res["p_ig_gap"] = float(abs(e.sum() - float(p_end - p_start)))
                preds["p_ig"] = (e, e[grow].sum())
            e = gxi_vec(real_s, a0, i)[:i, 0].cpu().numpy()
            preds["p_gxi"] = (e, e[grow].sum())
            with torch.no_grad():   # the total p_ig accounts for: P(a) - P(alpha -> 0+)
                ctx = (torch.arange(i + 1, device=dev) < i).to(a0.dtype)
                tot = float(real_s(a0)[0, 0] - real_s(a0 * (1e-12 * ctx + (1 - ctx)))[0, 0])
            res["p_gxi_sum"], res["p_total"] = float(e.sum()), tot
            e = e * (tot / e.sum())
            preds["p_gxi_resc"] = (e, e[grow].sum())
        else:
            with torch.no_grad():
                x0 = model.embed(ids)
                pr0 = torch.softmax(model.head(model.ln(soft_h(model, x0, i))), -1)[0]
                y = int(pr0.argmax())
                s_full = pr0[y]
                hd = soft_h(model, x0.expand(i, -1, -1), i, single)
                pd = torch.softmax(model.head(model.ln(hd)), -1)
                s_del, p_del = pd[:, y], pd.argmax(-1)
            real = (s_full - s_del).cpu().numpy()
            flips = (p_del != y).cpu().numpy()
            grow = torch.argsort(torch.as_tensor(real), descending=True)[: min(8, i)].tolist()
            kS = full.clone()
            kS[0, grow] = False
            with torch.no_grad():
                g_real = float(s_full - soft_readout(model, soft_h(model, x0, i, kS), y)[0])
            gates0 = torch.ones(1, i + 1, dtype=torch.float64, device=dev)
            fh = lambda g: soft_h(model, x0 * g[..., None], i)
            nf = args.feat_nodes or 512
            eh, h_end, h_start = ig_vec(fh, gates0, i, nf)
            gh = gxi_vec(fh, gates0, i)
            res["feat_gap"] = float((eh.sum(0) - (h_end - h_start)).abs().max() / (h_end - h_start).abs().max())   # relative: |h| ~ 1e9 on Born
            res["feat_nodes"] = nf
            preds = {}
            ep, p_end, p_start = ig_vec(lambda g: soft_readout(model, fh(g), y)[:, None], gates0, i, nf)
            e = ep[:i, 0].cpu().numpy()
            res["p_ig_gap"] = float(abs(e.sum() - float(p_end - p_start)))
            preds["p_ig"] = (e, e[grow].sum())
            read = lambda h: soft_readout(model, h, y)
        res["y"] = y
        # feat_ig and feat_lin, shared by both families
        with torch.no_grad():
            R0 = read(h_end[None])
            Rt = read(h_end[None] - eh[:i])
            preds["feat_ig"] = ((R0 - Rt).cpu().numpy(), float(R0 - read((h_end - eh[grow].sum(0))[None])))
        hq = h_end[None].clone().requires_grad_(True)
        (gR,) = torch.autograd.grad(read(hq).sum(), hq)
        lin = (eh[:i] @ gR[0]).detach().cpu().numpy()
        preds["feat_lin"] = (lin, lin[grow].sum())
        dh, gs = h_end - h_start, gh.sum(0)
        c = (gs @ dh) / (gs @ gs)
        res["feat_gxi_misfit"] = float((c * gs - dh).norm() / dh.norm())
        with torch.no_grad():
            preds["feat_gxi"] = ((R0 - read(h_end[None] - c * gh[:i])).cpu().numpy(),
                                 float(R0 - read((h_end - c * gh[grow].sum(0))[None])))
        lin = (gh[:i] @ gR[0]).detach().cpu().numpy()
        preds["feat_gxi_lin"] = (lin, lin[grow].sum())

        def flips_without(words):
            """Whether deleting these words together changes the real model's prediction."""
            k5 = full.clone()
            k5[0, words] = False
            with torch.no_grad():
                if model.family == "B":
                    return bool(born_real(model, ids, k5, i, y)[1][0] != y)
                return bool(model.head(model.ln(soft_h(model, x0, i, k5)))[0].argmax() != y)

        for mname, (pv, gp) in preds.items():
            for k, v in measures(pv, real, flips, j, gp, g_real, flips_without).items():
                res[f"{mname}_{k}"] = v
        per.append(res)
        if (n + 1) % 25 == 0:
            print(f"  {name}: {n + 1} positions ({time.time() - t0:.0f} s)", flush=True)
    methods = sorted({k.rsplit("_", 1)[0] for k in per[0] if k.endswith("_rho")})
    sm = {"seconds": time.time() - t0, "feat_gap_max": max(q["feat_gap"] for q in per),
          "feat_nodes": per[0]["feat_nodes"]}
    for g in ("feat_seconds", "feat_gxi_seconds", "feat_gxi_misfit"):
        if g in per[0]:
            sm[g + "_median"] = float(np.median([q[g] for q in per]))
    for g in ("bew_gap", "p_ig_gap", "readout_check"):
        if g in per[0]:
            sm[g + "_max"] = max(q[g] for q in per)
    for mname in methods:
        sm[mname] = {"rho": boot_median([q[f"{mname}_rho"] for q in per]),
                     "rr": boot_median([q[f"{mname}_rr"] for q in per]),
                     "grow8": boot_median([q[f"{mname}_grow8"] for q in per]),
                     **{k: boot_mean([q[f"{mname}_{k}"] for q in per]) for k in ("top1", "flip1", "copied", "topk", "bottom5")}}
    summary[name] = sm
    out_rows.append(dict(model=name, tag=TAGS[name], positions=per))
    f3 = lambda c: f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]"
    print(f"== {name} ({sm['seconds']:.0f} s; feat nodes {sm['feat_nodes']}, feat gap max {sm['feat_gap_max']:.1e}; "
          + ", ".join(f"{g} {sm[g]:.1e}" for g in sm if g.endswith(("_max", "_median")) and g != "feat_gap_max") + ")", flush=True)
    for mname in methods:
        s = sm[mname]
        print(f"  {mname:12s} rho {f3(s['rho'])}  rr {f3(s['rr'])}  top1 {f3(s['top1'])}  flip1 {f3(s['flip1'])}  "
              f"copied {f3(s['copied'])}  topk {f3(s['topk'])}  bottom5 {f3(s['bottom5'])}  grow8 {f3(s['grow8'])}", flush=True)
    del model
    torch.cuda.empty_cache()

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(dict(tags=TAGS, n=len(pos_rows), args=vars(args), summary=summary, rows=out_rows), open(args.out, "w"))
print("wrote", args.out)
