"""compare two files of float32 logit rows: logit_cmp.py ref.bin new.bin n_vocab [last]"""
import sys, numpy as np
V = int(sys.argv[3]); a = np.fromfile(sys.argv[1], np.float32).reshape(-1, V); b = np.fromfile(sys.argv[2], np.float32).reshape(-1, V)
n = min(len(a), len(b)); a, b = a[-n:].astype(np.float64), b[-n:].astype(np.float64)
lp = lambda x: x - x.max(1, keepdims=True) - np.log(np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True))
A, B = lp(a), lp(b); kl = (np.exp(A) * (A - B)).sum(1); top = a.argmax(1) == b.argmax(1)
cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
print(f"{n} rows: mean KL {kl.mean():.5f}  median {np.median(kl):.5f}  max {kl.max():.4f} | same top pick {top.sum()}/{n} | cosine min {cos.min():.6f} mean {cos.mean():.6f}")
