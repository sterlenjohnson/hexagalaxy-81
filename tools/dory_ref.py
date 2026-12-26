#!/usr/bin/env python3
"""Plain float32 reference for Dory 2.0, independent of the engine's kernels.
usage: dory_ref.py model.gguf ids.txt loops out.bin [last]   (logits, f32 [T][n_vocab])"""
import sys, struct, numpy as np
P, IDS, K, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
LAST = len(sys.argv) > 5
f = np.memmap(P, dtype=np.uint8, mode='r'); pos = 8
def rd(fmt):
    global pos
    n = struct.calcsize('<' + fmt); v = struct.unpack('<' + fmt, f[pos:pos + n].tobytes())[0]; pos += n; return v
def rs():
    global pos
    n = rd('Q'); s = f[pos:pos + n].tobytes(); pos += n; return s.decode('utf8', 'replace')
TY = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def val(t):
    global pos
    if t == 8: return rs()
    if t == 9:
        e, n = rd('I'), rd('Q')
        if e == 8:
            for _ in range(n): pos += struct.unpack('<Q', f[pos:pos + 8].tobytes())[0] + 8
            return None
        pos += struct.calcsize(TY[e]) * n; return None
    return rd(TY[t])
nt, nk = rd('Q'), rd('Q'); kv = {}
for _ in range(nk): k = rs(); kv[k] = val(rd('I'))
ts = {}
for _ in range(nt):
    n = rs(); d = [rd('Q') for _ in range(rd('I'))]; t = rd('I'); o = rd('Q'); ts[n] = (d, t, o)
base = (pos + 31) // 32 * 32
def deq(b, t):                                   # blocks -> float rows
    if t == 0: return b.view('<f4').astype(np.float32)
    if t == 12:                                  # Q4_K: 12 bytes 6-bit scales/mins, d, dmin (f16), 128 bytes
        b = b.reshape(-1, 144); d = b[:, 0:2].copy().view('<f2').astype(np.float32); m = b[:, 2:4].copy().view('<f2').astype(np.float32)
        s = b[:, 4:16].astype(np.int32); sc = np.concatenate([s[:, 0:4] & 63, (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)], 1); mn = np.concatenate([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], 1)
        q = b[:, 16:].reshape(-1, 4, 32); q = np.stack([q & 15, q >> 4], 2).reshape(-1, 8, 32).astype(np.float32)
        return ((d * sc)[:, :, None] * q - (m * mn)[:, :, None]).astype(np.float32).ravel()
    if t == 14:                                  # Q6_K: 128 bytes low nibbles, 64 bytes high 2 bits, 16 i8 scales, d
        b = b.reshape(-1, 210); lo = b[:, :128].reshape(-1, 2, 2, 32); hi = b[:, 128:192].reshape(-1, 2, 32); s = b[:, 192:208].view(np.int8).astype(np.float32); d = b[:, 208:210].copy().view('<f2').astype(np.float32)
        q = np.stack([(lo[:, :, 0] & 15) | ((hi & 3) << 4), (lo[:, :, 1] & 15) | (((hi >> 2) & 3) << 4), (lo[:, :, 0] >> 4) | (((hi >> 4) & 3) << 4), (lo[:, :, 1] >> 4) | ((hi >> 6) << 4)], 2).astype(np.float32) - 32
        return (q.reshape(-1, 16, 16) * (d * s)[:, :, None]).astype(np.float32).ravel()
    raise SystemExit(f'type {t}')
RB = {0: lambda n: 4 * n, 12: lambda n: n // 256 * 144, 14: lambda n: n // 256 * 210}
def T(n, rows=None):
    d, t, o = ts[n]; rb = RB[t](d[0]); nr = int(np.prod(d[1:])) if len(d) > 1 else 1; b = f[base + o:base + o + rb * nr]
    if rows is not None: b = b.reshape(nr, rb)[rows].reshape(-1)
    x = deq(np.array(b), t); return x.reshape(-1, d[0]) if len(d) > 1 else x
D = lambda k: kv['dory2.' + k]
E, NI, NR, NO = D('embedding_length'), D('input_layer_count'), D('recurrent_layer_count'), D('output_layer_count')
H, KH, HD, EPS = D('attention.head_count'), D('attention.head_count_kv'), D('attention.key_length'), D('attention.layer_norm_rms_epsilon')
HV, HK, SK, VD, M = D('ssm.time_step_rank'), D('ssm.group_count'), D('ssm.state_size'), D('ssm.inner_size'), D('ssm.householder_count'); SV = VD // HV; KD = HK * SK
pat, C, ML = D('layer_pattern'), D('loop_conditioning.hidden_size'), D('loop_conditioning.max_loops')
sig = lambda x: 1 / (1 + np.exp(-x)); silu = lambda x: x * sig(x); soft = lambda x: np.logaddexp(0, x)
rms = lambda x, w: x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w
lin = lambda n, x: x @ T(n + '.weight').T + T(n + '.bias')
def cond(k):
    fr = np.exp(np.arange(C // 2) * (-np.log(100.0) / (C // 2))); em = lambda v: np.concatenate([np.cos(100 * v * fr), np.sin(100 * v * fr)])
    return lin('loop_cond_down', silu(lin('loop_cond_up', np.concatenate([em((k + 1) / K), em(min(K, ML) / ML)]).astype(np.float32))))
def gdp(p, x):
    n = len(x); W = lambda s: T(f'blk.{p}.{s}.weight'); v, k, q, z = x @ W('attn_v').T, x @ W('attn_k').T, x @ W('attn_q').T, x @ W('attn_gate').T
    mix = np.concatenate([np.zeros((3, M * VD + (M + 1) * KD), np.float32), np.concatenate([v, k, q], 1)]); w = W('ssm_conv1d')
    c = silu(sum(mix[i:i + n] * w[:, i] for i in range(4)))
    v = c[:, :M * VD].reshape(n, M, HV, SV); k = c[:, M * VD:M * (VD + KD)].reshape(n, M, HK, SK); q = c[:, M * (VD + KD):].reshape(n, HK, SK)
    un = lambda a: a / np.sqrt((a * a).sum(-1, keepdims=True) + 1e-6); k, q = np.repeat(un(k), HV // HK, 2), np.repeat(un(q), HV // HK, 1)
    g = np.exp(soft(x @ W('ssm_alpha').T + T(f'blk.{p}.ssm_dt.bias')) * T(f'blk.{p}.ssm_a')); b = sig(x @ W('ssm_beta').T).reshape(n, M, HV)
    S = np.zeros((HV, SV, SK), np.float32); o = np.zeros((n, HV, SV), np.float32)
    for t in range(n):
        S = S * g[t][:, None, None]
        for m in range(M):
            d = (v[t, m] - np.einsum('hjk,hk->hj', S, k[t, m])) * b[t, m][:, None]; S = S + d[:, :, None] * k[t, m][:, None, :]
        o[t] = np.einsum('hjk,hk->hj', S, q[t]) / np.sqrt(SK)
    o = (o.reshape(n, VD) * silu(z)).reshape(n, HK, VD // HK); o = o / np.sqrt((o * o).mean(-1, keepdims=True) + EPS)
    return (o.reshape(n, VD) * T(f'blk.{p}.ssm_norm.weight')) @ W('ssm_out').T
def attn(p, x, past):                            # past: for last-loop mode unused in one batch (all positions are new)
    n = len(x); W = lambda s: T(f'blk.{p}.attn_{s}.weight'); q = (x @ W('q').T).reshape(n, H, HD); k = np.repeat((x @ W('k').T).reshape(n, KH, HD), H // KH, 1); v = np.repeat((x @ W('v').T).reshape(n, KH, HD), H // KH, 1)
    s = np.einsum('thd,chd->htc', q, k) / np.sqrt(HD); s[:, np.triu(np.ones((n, n), bool), 1)] = -np.inf; s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
    return np.einsum('htc,chd->thd', s, v).reshape(n, H * HD) @ W('output').T
def layer(p, x, c):
    y = rms(x, T(f'blk.{p}.attn_norm.weight')); g = 1
    if c is not None:
        y = y * (1 + lin(f'blk.{p}.loop_gamma', c)) + lin(f'blk.{p}.loop_beta', c); g = 1 + lin(f'blk.{p}.loop_gate', c)
        y = y + (y @ T(f'blk.{p}.loop_adapter_down.weight').T * lin(f'blk.{p}.loop_adapter_gate', c)) @ T(f'blk.{p}.loop_adapter_up.weight').T
    r = {'-': lambda: np.maximum(y @ T(f'blk.{p}.ffn_up.weight').T, 0) ** 2 @ T(f'blk.{p}.ffn_down.weight').T, '*': lambda: attn(p, y, None), 'M': lambda: gdp(p, y)}[pat[p]]()
    return x + r * g
ids = np.array([int(i) for i in open(IDS).read().split()]); x = T('token_embd.weight', ids)
for p in range(NI): x = layer(p, x, None)
h, st = x, x; al = soft(T('state_alpha.weight'))
for k in range(K):
    c = cond(k); li = st + h; cur = li
    if k: cur = rms(li, T('loop_entry_norm.weight')) * (1 + lin('loop_entry_gamma', c)) + lin('loop_entry_beta', c) + h * lin('loop_input_mix', c)
    for i in range(NR): cur = layer(NI + i, cur, c)
    new = st + sig(lin('state_update', li)) * al * (cur - st); st = st + (new - st) * (lin('loop_exit_gate', c) + (1 if k == 0 else 0))
for i in range(NO): st = layer(NI + NR + i, st, c)
st = rms(st, T('output_norm.weight')); nv = ts['output.weight'][0][1]
np.concatenate([st @ T('output.weight', slice(a, a + 16384)).T for a in range(0, nv, 16384)], 1).astype(np.float32).tofile(OUT)
