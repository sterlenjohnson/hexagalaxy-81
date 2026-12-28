#!/usr/bin/env python3
"""Score teacher-forced logit dumps (fold8 --tf-logits) against a base dump.

Usage: tf_metrics.py [--from N] [--stride N] [--raw] <ids.txt> <base.bin> <arm.bin>...

Row r of a dump holds the f32 logits P(. | ids[0..N + r*stride]); the true next token is the
id after it. Reports KL(base || arm) over the full vocabulary, the NLL of the true next token
and argmax agreement. Files are memory-mapped and read a row at a time: dumps are 1 MB per
position. --raw prints one line per arm for tools/quality.sh:
    rows kl_sum kl_max nll_base_sum nll_arm_sum argmax_hits
"""
import argparse
import os

import numpy as np


def logp(x):
    x = x.astype(np.float64)
    x -= x.max()
    return x - np.log(np.exp(x).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("ids"), ap.add_argument("base"), ap.add_argument("arms", nargs="+")
    a = ap.parse_args()
    ids = [int(t) for t in open(a.ids).read().split()]
    pos = list(range(a.start, len(ids), a.stride))
    size = os.path.getsize(a.base)
    if size % (4 * len(pos)):
        raise SystemExit("%s: %d bytes do not fit %d rows" % (a.base, size, len(pos)))
    nv = size // 4 // len(pos)
    base = np.memmap(a.base, np.float32, "r", shape=(len(pos), nv))
    use = [r for r, p in enumerate(pos) if p + 1 < len(ids)]
    for arm in a.arms:
        if os.path.getsize(arm) != size:
            raise SystemExit("%s: size differs from the base dump" % arm)
        x = np.memmap(arm, np.float32, "r", shape=(len(pos), nv))
        kl = []; nb = na = 0.0; hit = 0
        for r in use:
            lb, lx = logp(base[r]), logp(x[r])
            if not np.isfinite(lx).all():
                raise SystemExit("%s: row %d is not finite" % (arm, r))
            kl.append(float((np.exp(lb) * (lb - lx)).sum()))
            t = ids[pos[r] + 1]; nb -= lb[t]; na -= lx[t]
            hit += int(lb.argmax() == lx.argmax())
        n = len(use)
        if a.raw:
            print(n, sum(kl), max(kl), nb, na, hit)
        else:
            print("%-30s n %d  KL mean %.5f median %.5f max %.5f | NLL %.4f -> %.4f (%+.4f) | argmax %.1f%%"
                  % (os.path.basename(arm), n, sum(kl) / n, sorted(kl)[n // 2], max(kl), nb / n, na / n, (na - nb) / n, 100 * hit / n))


if __name__ == "__main__":
    main()
