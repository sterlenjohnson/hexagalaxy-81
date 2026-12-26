# Usage: python3 -I v81check.py <v81 PRM hvx.md> <skel.so> [llvm-objdump -d --mcpu=hexagonv73 output]
# Get hvx.md: https://docs.qualcomm.com/bundle/publicresource/80-N3040-23/topics/src_hvx-instruction-set.md
# v81check.py <hvx.md> <skel.so> [disasm.txt]: every HVX instruction word
# (ICLASS 0001 = HVX ALU/MPY/permute) in the binary must match a v81 PRM
# bitmap pattern; print the ones that don't, with their v73 disassembly.
import re, sys, html, struct, collections
t = open(sys.argv[1]).read()
pats = []
for tab in re.finditer(r'<caption><span class="caption-text">Bitmap</span></caption>(.*?)</table>', t, re.S):
    for row in re.finditer(r'<tr[^>]*>(.*?)</tr>', tab.group(1), re.S):
        cells = [html.unescape(re.sub(r'<[^>]+>', '', c)).strip() for c in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', row.group(1), re.S)]
        if len(cells) < 33: continue
        bits = cells[1:33]
        if not all(len(b) <= 1 for b in bits): continue
        mask = val = 0
        for i, b in enumerate(bits):
            sh = 31 - i
            if b in ('0', '1'):
                mask |= 1 << sh; val |= int(b) << sh
        if mask: pats.append((mask, val, cells[0]))
print("v81 patterns:", len(pats))
dis = {}
if len(sys.argv) > 3:
    for line in open(sys.argv[3]):
        m = re.match(r'\s*([0-9a-f]+):\s+(.*)', line)
        if m: dis[int(m.group(1), 16)] = m.group(2).strip()
d = open(sys.argv[2], 'rb').read()
# find .text via ELF32 section headers
shoff = struct.unpack_from('<I', d, 0x20)[0]; shentsize, shnum, shstrndx = struct.unpack_from('<HHH', d, 0x2e)
secs = [struct.unpack_from('<IIIIIIIIII', d, shoff + i * shentsize) for i in range(shnum)]
strtab = secs[shstrndx]
def name(s): o = strtab[4] + s[0]; return d[o:d.index(b'\0', o)].decode()
bad = collections.Counter(); ex = {}
total = 0
for s in secs:
    if name(s) != '.text': continue
    addr, off, size = s[3], s[4], s[5]
    for i in range(0, size, 4):
        w = struct.unpack_from('<I', d, off + i)[0]
        if (w >> 28) != 0b0001: continue
        total += 1
        if not any((w & m) == v for m, v, _ in pats):
            k = w & 0xffe0e0e0  # strip reg fields roughly
            bad[k] += 1; ex.setdefault(k, (addr + i, w))
print("HVX ICLASS-1 words:", total, "| not in v81 PRM:", sum(bad.values()))
for k, n in bad.most_common(40):
    a, w = ex[k]
    print(f"  {n:5d}x  {w:08x}  {dis.get(a, '?')}")
