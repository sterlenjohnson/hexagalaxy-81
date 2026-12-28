#!/usr/bin/env python3
"""API tests: starts `fold8 --serve` on a free port and checks the OpenAI, Anthropic and Ollama formats.

Usage: test_server.py [-k WORD] [--keep-log] -- fold8 arguments (-m MODEL ...)
-k runs only the tests whose name contains WORD. Output is greedy with exact routing, so replies repeat.
"""
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
cut = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
opts, args = sys.argv[1:cut], sys.argv[cut + 1:]
only = opts[opts.index("-k") + 1] if "-k" in opts else ""
if "-m" not in args:
    sys.exit(__doc__)
model = args[args.index("-m") + 1]
os.makedirs("tools/out/server", exist_ok=True)
LOG = "tools/out/server/log.txt"
proc = port = None


def start(extra=()):
    global proc, port
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, FOLD8_HOT_EXPERTS="0")
    env.setdefault("FOLD8_ROUTE_SWAP", "-1")
    a = [os.environ.get("FOLD8_BIN", "./fold8")] + args + ["--serve", "--port", str(port), "--temp", "0"] + list(extra)
    if "-c" not in args:
        a += ["-c", "4096"]
    proc = subprocess.Popen(["bash", "tools/memguard.sh"] + a, stdout=open(LOG, "a"), stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)
    for _ in range(240):
        try:
            if req("GET", "/health")[0] == 200:
                return
        except OSError:
            pass
        if proc.poll() is not None:
            break
        time.sleep(0.5)
    sys.exit(f"the server did not start, see {LOG}")


def stop():
    kids = subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True).stdout.split()
    for k in kids:
        try:
            os.kill(int(k), signal.SIGINT)
        except ProcessLookupError:
            pass
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


def req(method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    b = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    c.request(method, path, b, dict({"Content-Type": "application/json"}, **(headers or {})))
    r = c.getresponse()
    d = r.read()
    c.close()
    return r.status, d


def post(path, body, want=200):
    st, d = req("POST", path, body)
    assert st == want, f"{path}: status {st}, {d[:200]}"
    return json.loads(d)


def sse(path, body):
    st, d = req("POST", path, dict(body, stream=True))
    assert st == 200, f"{path}: status {st}"
    return [json.loads(x[6:]) for x in d.decode().split("\n") if x.startswith("data: ") and x != "data: [DONE]"]





def msgs(*t):
    return [{"role": ("user", "assistant")[i % 2], "content": x} for i, x in enumerate(t)]


# one call per format -> (text, finish reason)
def oai(m, n=48, stream=False, **kw):
    b = dict(messages=m, max_tokens=n, enable_thinking=False, **kw)
    if not stream:
        c = post("/v1/chat/completions", b)["choices"][0]
        return c["message"]["content"], c["finish_reason"]
    ev = sse("/v1/chat/completions", b)
    ch = [e["choices"][0] for e in ev if e["choices"]]
    return "".join(c["delta"].get("content") or "" for c in ch), ch[-1]["finish_reason"]


def anth(m, n=48, stream=False, stop=None, **kw):
    b = dict(messages=m, max_tokens=n, thinking={"type": "disabled"}, **kw)
    if stop:
        b["stop_sequences"] = [stop] if isinstance(stop, str) else stop
    if not stream:
        r = post("/v1/messages", b)
        return "".join(x.get("text", "") for x in r["content"]), r["stop_reason"]
    ev = sse("/v1/messages", b)
    t = "".join(e["delta"].get("text", "") for e in ev if e["type"] == "content_block_delta")
    return t, [e for e in ev if e["type"] == "message_delta"][0]["delta"]["stop_reason"]


def oll(m, n=48, stream=False, **kw):
    b = dict(messages=m, think=False, stream=stream, options=dict(dict(num_predict=n, temperature=0), **kw))
    st, d = req("POST", "/api/chat", b)
    assert st == 200, st
    ev = [json.loads(x) for x in d.decode().split("\n") if x]
    assert ev[-1]["done"] is True
    return "".join(e["message"]["content"] for e in ev), ev[-1]["done_reason"]


COUNT = msgs("Write the numbers from 1 to 12 separated by a comma and a space, nothing else.")
SEQ = "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12"
STORY = msgs("Write one sentence about the sea.")


def test_formats_agree():
    a = oai(COUNT)
    assert a[0].strip() == SEQ and a[1] == "stop", a
    for f in (oai, anth, oll):
        for s in (False, True):
            t, why = f(COUNT, stream=s)
            assert t == a[0], (f.__name__, s, t)
            assert why in ("stop", "end_turn"), why


def test_length():
    for f in (oai, anth, oll):
        for s in (False, True):
            assert f(COUNT, 5, s)[1] in ("length", "max_tokens"), (f.__name__, s)


def test_stop_strings():
    """nothing of the stop string may leak, nothing before it may be lost"""
    full = oai(COUNT)[0]
    for st in ("7", ", 7", "5, 6, 7", "6, 7,", " 9, 10, 11"):
        want = full[:full.index(st)]
        for f in (oai, anth, oll):
            for s in (False, True):
                t, why = f(COUNT, stream=s, stop=st)
                assert t == want, (f.__name__, s, st, t)
                assert why in ("stop", "stop_sequence"), why
    # a beginning that never completes must still be sent
    for f in (oai, anth, oll):
        for s in (False, True):
            assert f(COUNT, stream=s, stop="12, 13")[0] == full, (f.__name__, s)
    # the earliest of several wins, and Anthropic names it
    r = post("/v1/messages", dict(messages=COUNT, max_tokens=48, thinking={"type": "disabled"}, stop_sequences=["9", "4,"]))
    assert r["stop_sequence"] == "4,", r


def test_seed():
    def go(seed, f=oai):
        kw = dict(temperature=1.0, seed=seed)
        return f(STORY, 24, **kw)[0]
    a = go(7)
    assert a == go(7), "the same seed gave two texts"
    assert len({a, go(8), go(9), go(10)}) > 1, "seeds make no difference"
    assert go(7, oll) == a, "Ollama's options.seed differs"


def test_ollama_generate():
    r = post("/api/generate", {"prompt": COUNT[0]["content"], "stream": False, "think": False, "options": {"temperature": 0}})
    assert r["response"].strip() == SEQ and r["eval_count"] > 10, r


def test_completions():
    r = post("/v1/completions", {"prompt": "one two three four five", "max_tokens": 6, "stop": ["\n"]})
    assert r["choices"][0]["text"] and r["usage"]["prompt_tokens"] >= 5, r


def test_thinking():
    r = post("/v1/chat/completions", {"messages": msgs("What is 3+4?"), "max_tokens": 200, "enable_thinking": True})
    m = r["choices"][0]["message"]
    assert m.get("reasoning_content") and "<think>" not in m["content"], m


def test_conversation():
    """later turns and a regenerated reply give what a fresh start gives"""
    m = msgs("My name is Ada. Just say hello.")
    a = oai(m, 24)[0]
    m2 = m + [{"role": "assistant", "content": a}, {"role": "user", "content": "What is my name? One word."}]
    b = oai(m2, 12)[0]
    assert "Ada" in b, b
    assert oai(m2, 12)[0] == b, "regenerated reply differs"
    oai(COUNT, 8)
    assert oai(m2, 12)[0] == b, "reply differs after another conversation"


def test_tools():
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    m = msgs("What is the weather in Paris? Use the tool.")
    c = post("/v1/chat/completions", {"messages": m, "tools": tools, "max_tokens": 120, "enable_thinking": False})["choices"][0]
    assert c["finish_reason"] == "tool_calls", c
    f = c["message"]["tool_calls"][0]["function"]
    assert f["name"] == "get_weather" and "Paris" in json.loads(f["arguments"])["city"], f


def test_lists():
    size = 0
    for i in range(1, 100):
        p = re.sub(r"-00001-of-", "-%05d-of-" % i, model)
        if i > 1 and p == model or not os.path.exists(p):
            break
        size += os.path.getsize(p)
    if "--engram" in args:
        size += os.path.getsize(args[args.index("--engram") + 1])
    for p in ("/api/ps", "/api/tags"):
        r = json.loads(req("GET", p)[1])
        assert r["models"][0]["size"] == size, (p, r["models"][0]["size"], size)
    assert json.loads(req("GET", "/v1/models")[1])["data"][0]["context_length"] > 0
    assert post("/api/show", {})["details"]["family"]
    assert post("/v1/messages/count_tokens", {"messages": COUNT})["input_tokens"] > 10


def test_errors():
    assert req("POST", "/v1/chat/completions", b"{nope")[0] == 400
    assert req("POST", "/v1/nothing", {})[0] == 404
    assert req("GET", "/nothing")[0] == 404
    assert req("GET", "/health", headers={"Origin": "https://example.com"})[0] == 403
    assert req("GET", "/health", headers={"Origin": "http://localhost:3000"})[0] == 200
    st, _ = req("POST", "/v1/chat/completions", {"messages": msgs("word " * 40000)})
    assert st == 400, st


def test_client_leaves():
    """a client that hangs up in the middle must not disturb the next one"""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=msgs("Count to 500."), stream=True, max_tokens=400,
              enable_thinking=False)).encode(), {"Content-Type": "application/json"})
    c.getresponse().read(200)
    c.sock.close() if c.sock else c.close()
    t = time.time()
    assert oai(COUNT)[0].strip() == SEQ
    assert time.time() - t < 60


def test_same_as_command_line():
    """the server's reply is the one the command line prints"""
    q = "Explain in three sentences why the sky is blue."
    a = oai(msgs(q), n=60)[0]
    stop()
    env = dict(os.environ, FOLD8_HOT_EXPERTS="0")
    env.setdefault("FOLD8_ROUTE_SWAP", "-1")
    cmd = [os.environ.get("FOLD8_BIN", "./fold8")] + args + ["--temp", "0", "-n", "60", "-p", q]
    if "-c" not in args:
        cmd += ["-c", "4096"]
    b = subprocess.run(["bash", "tools/memguard.sh"] + cmd, capture_output=True, text=True, env=env, timeout=600).stdout
    start()
    assert a.strip() == b.strip(), f"\nserver: {a!r}\nprogram: {b!r}"


if __name__ == "__main__":
    open(LOG, "w").close()
    tests = [(k[5:], f) for k, f in list(globals().items()) if k.startswith("test_") and only in k]
    skip = os.environ.get("SKIP", "").split()
    start()
    bad = 0
    try:
        for name, f in tests:
            if name in skip:
                print(f"{name:20} skipped", flush=True)
                continue
            t = time.time()
            try:
                f()
                print(f"{name:20} ok     {time.time() - t:6.1f} s", flush=True)
            except Exception as e:
                bad += 1
                print(f"{name:20} FAILED {type(e).__name__}: {str(e)[:400]}", flush=True)
                if proc.poll() is not None:
                    sys.exit(f"the server is gone, see {LOG}")
    finally:
        stop()
    low = re.findall(r"memguard: low (\d+)", open(LOG).read())
    print(f"passed {len(tests) - bad}, failed {bad}; lowest free memory {low[-1] if low else '?'} MB")
    sys.exit(bad > 0)
