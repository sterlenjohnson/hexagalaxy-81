#!/usr/bin/env python3
"""Score short questions, each in a fresh conversation, greedy.

Usage: ask.py TAG [ENV=..]... -- fold8 arguments (-m MODEL ...)
Questions: tools/questions.txt, "question|answer". Replies go to tools/out/ask/TAG.txt.
With 100 questions a difference of a few answers is noise: compare which ones changed.
"""
import os
import re
import subprocess
import sys

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
cut = sys.argv.index("--")
tag, envs, args = sys.argv[1], sys.argv[2:cut], sys.argv[cut + 1:]
qs = [l.rstrip("\n").rsplit("|", 1) for l in open("tools/questions.txt") if "|" in l]
n = int(os.environ.get("ASK_N", len(qs)))
qs = qs[:n]
out = "tools/out/ask"
os.makedirs(out, exist_ok=True)
env = dict(os.environ, FOLD8_HOT_EXPERTS="0")
env.update(e.split("=", 1) for e in envs)
text = "".join(q.replace("\\n", " ; ") + "\n/reset\n" for q, _ in qs) + "/exit\n"
p = subprocess.run(["bash", "tools/memguard.sh", os.environ.get("FOLD8_BIN", "./fold8")] + args + ["--chat", "--temp", "0", "-n", "120"],
                   input=text, capture_output=True, text=True, env=env)
open(f"{out}/{tag}.txt", "w").write(p.stdout)
open(f"{out}/{tag}.err", "w").write(p.stderr)
rep = [x.strip() for x in p.stdout.split("\n> ")[1::2]]
if p.returncode or len(rep) < len(qs):
    sys.exit(f"{tag}: rc {p.returncode}, {len(rep)} of {len(qs)} replies; see {out}/{tag}.err")


def right(r, a):
    s = re.sub(r"[*`$\\]", "", r.lower())
    if re.fullmatch(r"\d+(, \d+)+", a):
        return re.search(r"\D+".join(a.split(", ")), s)
    if len(a) >= 12:
        return a in s
    return re.search(r"(?<![\w.])" + re.escape(a) + r"(?![\w])", s)


ok = [bool(right(r, a)) for (_, a), r in zip(qs, rep)]
open(f"{out}/{tag}.ok", "w").write("".join("01"[x] for x in ok) + "\n")
print(f"{tag}: {sum(ok)}/{len(qs)} right")
for (q, a), r, x in zip(qs, rep, ok):
    if not x:
        print(f"   miss: {q[:60]} | want {a} | got {r[-60:]!r}")
