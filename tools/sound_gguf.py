#!/usr/bin/env python3
"""Convert the two hearing models to GGUF for fold8 (needs only numpy):
  sound_gguf.py whisper <dir with model.safetensors, vocab.json, added_tokens.json, config.json, generation_config.json> out.gguf
  sound_gguf.py ast     <dir with model.safetensors, config.json> out.gguf"""
import json, mmap, struct, sys
import numpy as np
kind, d, out = sys.argv[1:4]
f = open(d + '/model.safetensors', 'rb'); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
n = struct.unpack('<Q', mm[:8])[0]; hdr = json.loads(mm[8:8 + n]); base = 8 + n
cfg = json.load(open(d + '/config.json')); kv = []
def s(x): x = x if isinstance(x, bytes) else x.encode(); return struct.pack('<Q', len(x)) + x
def num(k, v): kv.append(s(k) + struct.pack('<II', 4, v))
def txt(k, v): kv.append(s(k) + struct.pack('<I', 8) + s(v))
def ints(k, v): kv.append(s(k) + struct.pack('<IIQ', 9, 5, len(v)) + np.asarray(v, '<i4').tobytes())
def strs(k, v): kv.append(s(k) + struct.pack('<IIQ', 9, 8, len(v)) + b''.join(map(s, v)))
if kind == 'whisper':
    txt('general.architecture', 'whisper')
    for k in ('d_model', 'encoder_layers', 'decoder_layers', 'encoder_attention_heads', 'decoder_attention_heads', 'encoder_ffn_dim', 'num_mel_bins', 'vocab_size', 'max_target_positions'): num('whisper.' + k, cfg[k])
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; k = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + k); k += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}; v = [b''] * cfg['vocab_size']
    for t, i in json.load(open(d + '/vocab.json')).items(): v[i] = bytes(inv[c] for c in t) if all(c in inv for c in t) else t.encode()
    for t, i in json.load(open(d + '/added_tokens.json')).items():
        if i < len(v): v[i] = t.encode()
    strs('whisper.tokens', v); g = json.load(open(d + '/generation_config.json')); ints('whisper.suppress', g['suppress_tokens']); ints('whisper.begin_suppress', g['begin_suppress_tokens'])
else:
    txt('general.architecture', 'ast')
    for k in ('hidden_size', 'num_hidden_layers', 'num_attention_heads', 'intermediate_size', 'num_mel_bins', 'max_length', 'frequency_stride', 'time_stride', 'patch_size'): num('ast.' + k, cfg[k])
    l = cfg['id2label']; strs('ast.labels', [l[str(i)] for i in range(len(l))])
T = {'F16': '<f2', 'F32': '<f4'}; ten = []
for name, h in hdr.items():
    if name == '__metadata__' or name == 'proj_out.weight': continue
    a = np.frombuffer(mm, T[h['dtype']], count=int(np.prod(h['shape'])), offset=base + h['data_offsets'][0]).reshape(h['shape'])
    if a.ndim > 2: a = a.reshape(a.shape[0], -1) if a.shape[0] > 1 else a.reshape(-1, a.shape[-1])
    a = a.astype('<f2') if a.ndim == 2 else a.astype('<f4')
    ten.append((name.removeprefix('model.').removeprefix('audio_spectrogram_transformer.'), a))
info = b''; off = 0
for name, a in ten:
    info += s(name) + struct.pack('<I', a.ndim) + b''.join(struct.pack('<Q', x) for x in a.shape[::-1]) + struct.pack('<IQ', 1 if a.dtype == np.dtype('<f2') else 0, off); off += (a.nbytes + 31) // 32 * 32
o = open(out, 'wb'); o.write(b'GGUF' + struct.pack('<IQQ', 3, len(ten), len(kv)) + b''.join(kv) + info); o.write(b'\0' * (-o.tell() % 32))
for name, a in ten: o.write(a.tobytes()); o.write(b'\0' * (-a.nbytes % 32))
print(len(ten), 'tensors', o.tell() / 1e6, 'MB')
