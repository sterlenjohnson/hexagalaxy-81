#!/usr/bin/env python3
import struct, sys, os, collections, re

path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    '~/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf')
f = open(path, 'rb')
magic, ver, nt, nkv = struct.unpack('<4sIQQ', f.read(24))

def rd():
    n, = struct.unpack('<Q', f.read(8))
    return f.read(n)

def rv(t):
    if t == 0: return f.read(1)[0]
    if t == 1: return struct.unpack('<b', f.read(1))[0]
    if t == 7: return bool(f.read(1)[0])
    if t == 2: return struct.unpack('<H', f.read(2))[0]
    if t == 3: return struct.unpack('<h', f.read(2))[0]
    if t == 4: return struct.unpack('<I', f.read(4))[0]
    if t == 5: return struct.unpack('<i', f.read(4))[0]
    if t == 6: return struct.unpack('<f', f.read(4))[0]
    if t == 10: return struct.unpack('<Q', f.read(8))[0]
    if t == 11: return struct.unpack('<q', f.read(8))[0]
    if t == 12: return struct.unpack('<d', f.read(8))[0]
    if t == 8: return rd()
    if t == 9:
        et, = struct.unpack('<I', f.read(4))
        n, = struct.unpack('<Q', f.read(8))
        if et == 8:
            return [rd() for _ in range(n)]
        return [rv(et) for _ in range(n)]
    raise ValueError(t)

kv = {}
for _ in range(nkv):
    k = rd().decode()
    t, = struct.unpack('<I', f.read(4))
    kv[k] = rv(t)

want = sys.argv[2] if len(sys.argv) > 2 else 'summary'
if want == 'kv':
    for k, v in kv.items():
        if k in ('tokenizer.ggml.tokens', 'tokenizer.ggml.merges', 'tokenizer.ggml.token_type'):
            print(k, '<len', len(v), '>')
        elif k == 'tokenizer.chat_template':
            print(k, '<len', len(v), '>')
        else:
            s = repr(v)
            print(k, '=', s[:300])
    sys.exit(0)

tensors = []
for _ in range(nt):
    name = rd().decode()
    nd, = struct.unpack('<I', f.read(4))
    dims = tuple(struct.unpack('<' + 'Q' * nd, f.read(8 * nd)))
    typ, = struct.unpack('<I', f.read(4))
    off, = struct.unpack('<Q', f.read(8))
    tensors.append((name, dims, typ, off))

qn = {0:'F32',1:'F16',8:'Q8_0',12:'Q4_K',13:'Q5_K',16:'IQ2_XXS',17:'IQ2_XS',19:'IQ1_S',20:'IQ4_NL',29:'IQ1_M',30:'BF16'}
if want == 'special':
    for name, dims, typ, off in tensors:
        if not name.startswith('blk.'):
            print(f'{name:35s} {str(dims):28s} {qn.get(typ,typ)}')
elif want == 'layers':
    il = int(sys.argv[3])
    for name, dims, typ, off in tensors:
        if name.startswith(f'blk.{il}.'):
            print(f'{name[7:]:38s} {str(dims):28s} {qn.get(typ,typ)}')
else:
    suf = collections.defaultdict(collections.Counter)
    for name, dims, typ, off in tensors:
        m = re.match(r'blk\.(\d+)\.(.*)', name)
        if not m:
            continue
        suf[m.group(2)][(dims, qn.get(typ, typ))] += 1
    for s, c in sorted(suf.items()):
        print(f'{s:38s}', ' ; '.join(f'{k[0]} {k[1]} x{v}' for k, v in c.items()))
