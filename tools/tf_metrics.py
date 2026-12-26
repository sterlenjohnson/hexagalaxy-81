#!/usr/bin/env python3
"""Step-2 fidelity matrix for teacher-forced logits dumps (stdlib only).

Usage: tf_metrics.py <ref_ids.txt> <base.bin> <arm.bin> [arm2.bin ...]

ref_ids.txt: whitespace-separated token ids of the reference sequence (from
--dump-tokens). Row r of each dump = next-token distribution P(. | ref[0..r])
(n_vocab f32), so rows == len(ids) and n_vocab = filesize/4/len(ids).
Compared metrics per position r (true next token = ids[r+1]):
  - KL(P_base || P_arm): full-vocab softmax, mean + max
  - NLL of the true next token under each arm, and the delta
  - logit cosine, mean + min
  - top-10 overlap (mean) and argmax agreement
"""
import array
import heapq
import math
import operator
import sys

mul = operator.mul
exp = math.exp


def load(path):
    with open(path, "rb") as f:
        b = f.read()
    v = array.array("f")
    v.frombytes(b)
    return v


def main():
    ref_path, base_path = sys.argv[1], sys.argv[2]
    arms = sys.argv[3:]
    ids = [int(t) for t in open(ref_path).read().split()]
    vb = load(base_path)
    assert len(vb) % len(ids) == 0, "dump size not a multiple of ref len"
    n_vocab = len(vb) // len(ids)
    rows = len(ids) - 1  # last row has no true-next token in ids
    print("positions: %d (ref ids %d, n_vocab %d)" % (rows, len(ids), n_vocab))

    base_lse = [0.0] * rows
    base_top = [None] * rows
    base_nll = [0.0] * rows
    for r in range(rows):
        x = vb[r * n_vocab : (r + 1) * n_vocab]
        m = max(x)
        s = 0.0
        for v in x:
            s += exp(v - m)
        lse = m + math.log(s)
        base_lse[r] = lse
        base_nll[r] = -(x[ids[r + 1]] - lse)
        base_top[r] = set(heapq.nlargest(10, range(n_vocab), x.__getitem__))

    for arm in arms:
        va = load(arm)
        rr = min(rows, len(va) // n_vocab)
        kl_sum = kl_max = cos_sum = cos_min = ov_sum = am = nll_a = 0.0
        # position buckets: shows state-compounding vs per-step noise
        buckets = [(0, 10), (10, 40), (40, 90), (90, rr)]
        bstats = [[0.0, 0.0, 0] for _ in buckets]  # cos_sum, kl_sum, n
        for r in range(rr):
            xa = va[r * n_vocab : (r + 1) * n_vocab]
            xb = vb[r * n_vocab : (r + 1) * n_vocab]
            ma = max(xa)
            sa = 0.0
            for v in xa:
                sa += exp(v - ma)
            lse_a = ma + math.log(sa)
            lse_b = base_lse[r]
            kl = 0.0
            for i in range(n_vocab):
                pb = exp(xb[i] - lse_b)
                if pb > 1e-9:
                    kl += pb * ((xb[i] - lse_b) - (xa[i] - lse_a))
            kl_sum += kl
            if kl > kl_max:
                kl_max = kl
            nll_a += -(xa[ids[r + 1]] - lse_a)
            dot = sum(map(mul, xa, xb))
            na = sum(map(mul, xb, xb))
            nb = sum(map(mul, xa, xa))
            cos = dot / math.sqrt(na * nb) if na > 0 and nb > 0 else 1.0
            cos_sum += cos
            if r == 0 or cos < cos_min:
                cos_min = cos
            ta = set(heapq.nlargest(10, range(n_vocab), xa.__getitem__))
            ov_sum += len(ta & base_top[r]) / 10.0
            # argmax agreement (index of the max; no float-equality precheck)
            am += 1.0 if xa.index(ma) == xb.index(max(xb)) else 0.0
            for bi, (lo, hi) in enumerate(buckets):
                if lo <= r < hi:
                    bstats[bi][0] += cos
                    bstats[bi][1] += kl
                    bstats[bi][2] += 1
                    break
        nb_mean = sum(base_nll[:rr]) / rr
        na_mean = nll_a / rr
        print("%-34s KL mean %.5f max %.5f | NLL base %.4f arm %.4f delta %+.4f | "
              "cos mean %.8f min %.8f | top10 %.2f/10 | argmax %.1f%%"
              % (arm.split("/")[-1], kl_sum / rr, kl_max, nb_mean, na_mean,
                 na_mean - nb_mean, cos_sum / rr, cos_min, ov_sum / rr,
                 100 * am / rr))
        for bi, (lo, hi) in enumerate(buckets):
            n = bstats[bi][2]
            if n:
                print("    pos %3d-%3d: cos %.8f  KL %.5f  (n=%d)"
                      % (lo, hi - 1, bstats[bi][0] / n, bstats[bi][1] / n, n))


if __name__ == "__main__":
    main()