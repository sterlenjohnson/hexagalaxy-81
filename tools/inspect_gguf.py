#!/usr/bin/env python3
"""Minimal GGUF v2/v3 reader used to inspect the model we are going to run."""
import sys, struct, json

class R:
    def __init__(self, f):
        self.f = f
    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("short read")
        return b
    def u32(self): return struct.unpack('<I', self.read(4))[0]
    def i32(self): return struct.unpack('<i', self.read(4))[0]
    def u64(self): return struct.unpack('<Q', self.read(8))[0]
    def i64(self): return struct.unpack('<q', self.read(8))[0]
    def f32(self): return struct.unpack('<f', self.read(4))[0]
    def f64(self): return struct.unpack('<d', self.read(8))[0]
    def s(self):
        n = self.u64()
        return self.read(n).decode('utf-8', 'replace')

SCALAR = {0:('B',1),1:('b',1),2:('H',2),3:('h',2),4:('I',4),5:('i',4),
          6:('f',4),7:('?',1),10:('Q',8),11:('q',8),12:('d',8)}
TYPES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',
         10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',
         16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',
         21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',
         27:'I64',28:'F64',29:'IQ1_M',30:'BF16',34:'TQ1_0',35:'TQ2_0'}

def read_kv(r):
    key = r.s()
    t = r.u32()
    if t == 8:
        return key, r.s()
    if t == 9:
        et = r.u32()
        n = r.u64()
        if et == 8:
            vals = [r.s() for _ in range(n)]
        elif et in SCALAR:
            fmt, sz = SCALAR[et]
            vals = list(struct.unpack('<%d%s' % (n, fmt), r.read(n*sz)))
        else:
            raise ValueError("array elem type %d" % et)
        return key, vals
    if t in SCALAR:
        fmt, sz = SCALAR[t]
        return key, struct.unpack('<' + fmt, r.read(sz))[0]
    raise ValueError("kv type %d" % t)

def main(path):
    with open(path, 'rb') as f:
        r = R(f)
        magic = r.read(4)
        assert magic == b'GGUF', magic
        ver = r.u32(); nt = r.u64(); nkv = r.u64()
        print("file      :", path)
        print("version   :", ver, " tensors:", nt, " kv:", nkv)
        meta = {}
        for _ in range(nkv):
            k, v = read_kv(r)
            meta[k] = v
        for k in sorted(meta):
            v = meta[k]
            if isinstance(v, list):
                if k.endswith('tokens'):
                    print("%-42s array[%d] first=%r" % (k, len(v), v[:4]))
                elif k.endswith('merges'):
                    print("%-42s array[%d] first=%r" % (k, len(v), v[:4]))
                elif k.endswith('token_type'):
                    print("%-42s array[%d] first=%r" % (k, len(v), v[:8]))
                else:
                    print("%-42s array[%d] %r" % (k, len(v), v[:8]))
            else:
                print("%-42s %r" % (k, v))
        align = meta.get('general.alignment', 32)
        tensors = []
        for _ in range(nt):
            name = r.s(); nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            tt = r.u32(); off = r.u64()
            tensors.append((name, dims, tt, off))
        hdr_end = f.tell()
        data_off = (hdr_end + align - 1) // align * align
        print("\nheader end: %d  data start: %d  align: %d" % (hdr_end, data_off, align))
        print("%-44s %-22s %-8s %s" % ("tensor", "shape", "type", "offset"))
        total = 0
        for name, dims, tt, off in tensors:
            print("%-44s %-22s %-8s %d" % (name, 'x'.join(map(str, dims)), TYPES.get(tt, str(tt)), off))
            total += 1
        print("\ntensors:", total)
        # quick sanity: last tensor end vs file size
        import os
        print("file size:", os.path.getsize(path))

if __name__ == '__main__':
    main(sys.argv[1])
