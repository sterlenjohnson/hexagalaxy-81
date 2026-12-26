#!/usr/bin/env python3
"""Summarise a fold8 hot-expert profile (~/.cache/fold8/hot-<model>.txt).

usage: hot_profile.py [profile] [--mib-per-expert 0.69] [--top 10] [--pre-w 1.0]

Prints the profile's history (decayed token counts, sessions, last update),
how concentrated routing is (how many experts cover 50/80/90/95% of decode
and prefill uses, and the RAM that would take), the most and least
concentrated layers, and the overall top experts.
"""
import glob, math, os, sys, time


def load(path):
    with open(path) as f:
        hdr = f.readline().split()
        ver, nl, ne = int(hdr[1]), int(hdr[2]), int(hdr[3])
        meta, rows = {}, []
        for ln in f:
            if ln.startswith('#'):
                t = ln[1:].split()
                meta = {t[i]: float(t[i + 1]) for i in range(0, len(t) - 1, 2)}
                continue
            p = ln.split()
            if len(p) < 3:
                continue
            d = float(p[2])
            pr = float(p[3]) if ver >= 2 and len(p) > 3 else 0.0
            rows.append((int(p[0]), int(p[1]), d, pr))
    return ver, nl, ne, meta, rows


def coverage(vals, fracs):
    v = sorted(vals, reverse=True)
    tot = sum(v) or 1.0
    out, acc, i = [], 0.0, 0
    for fr in fracs:
        while i < len(v) and acc < fr * tot:
            acc += v[i]
            i += 1
        out.append(i)
    return out


def main():
    args = sys.argv[1:]
    def opt(name, default):
        if name in args:
            k = args.index(name)
            val = args[k + 1]
            del args[k:k + 2]
            return type(default)(val)
        return default
    mib = opt('--mib-per-expert', 0.69)
    top = opt('--top', 10)
    pre_w = opt('--pre-w', 1.0)
    if args:
        path = args[0]
    else:
        c = sorted(glob.glob(os.path.expanduser('~/.cache/fold8/hot-*.txt')), key=os.path.getmtime)
        if not c:
            sys.exit('no profile in ~/.cache/fold8')
        path = c[-1]
    ver, nl, ne, meta, rows = load(path)
    print(f'{path}\n  v{ver}: {nl} layers x {ne} experts, {len(rows)} experts listed')
    if meta:
        age = time.time() - meta.get('updated', time.time())
        print(f"  decayed tokens: decode {meta.get('tokens_dec', 0):.0f}, prefill {meta.get('tokens_pre', 0):.0f}"
              f"  sessions {meta.get('sessions', 0):.0f}  half-life {meta.get('halflife', 0):.0f} tok"
              f"  updated {age / 3600:.1f} h ago")
    fr = (0.5, 0.8, 0.9, 0.95)
    for name, idx in (('decode', 2), ('prefill', 3)):
        vals = [r[idx] for r in rows]
        if sum(vals) <= 0:
            continue
        cv = coverage(vals, fr)
        print(f'  {name:8s} experts for ' + '  '.join(
            f'{int(f * 100)}%: {n} ({n * mib / 1024:.1f} GiB)' for f, n in zip(fr, cv)))
    # decode vs prefill agreement: share of decode uses that the prefill top-N covers
    dec = {(r[0], r[1]): r[2] for r in rows}
    pre = {(r[0], r[1]): r[3] for r in rows}
    if sum(pre.values()) > 0 and sum(dec.values()) > 0:
        n = coverage(list(dec.values()), (0.9,))[0]
        ptop = set(sorted(pre, key=pre.get, reverse=True)[:n])
        share = sum(v for k, v in dec.items() if k in ptop) / sum(dec.values())
        print(f'  prefill-ranked top {n} covers {share * 100:.1f}% of decode uses '
              f'(decode-ranked: 90%)')
    # per-layer concentration: normalised entropy of the combined score
    per = {}
    for l, e, d, p in rows:
        per.setdefault(l, []).append(d + pre_w * p)
    ent = {}
    for l, v in per.items():
        t = sum(v)
        h = -sum(x / t * math.log(x / t) for x in v if x > 0)
        ent[l] = h / math.log(ne)
    order = sorted(ent, key=ent.get)
    print('  most concentrated layers (entropy/max, experts for 80%): ' + ', '.join(
        f'L{l} {ent[l]:.2f}/{coverage(per[l], (0.8,))[0]}' for l in order[:5]))
    print('  least concentrated layers: ' + ', '.join(
        f'L{l} {ent[l]:.2f}/{coverage(per[l], (0.8,))[0]}' for l in order[-5:]))
    rank = sorted(rows, key=lambda r: r[2] + pre_w * r[3], reverse=True)
    print(f'  top {top} experts (layer:expert dec/pre): ' + '  '.join(
        f'{l}:{e} {d:.0f}/{p:.0f}' for l, e, d, p in rank[:top]))


if __name__ == '__main__':
    main()
