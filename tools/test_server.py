#!/usr/bin/env python3
"""API tests: starts `fold8 --serve` on a free port and checks the OpenAI, Anthropic and Ollama formats.

Usage: test_server.py [-k WORD] [--keep-log] -- fold8 arguments (-m MODEL ...)
-k runs only the tests whose name contains WORD. Output is greedy with exact routing, so replies repeat.
"""
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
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


RULES = "You are the help desk of a small library. " + " ".join(
    f"Rule {i}: shelf {i} holds the books about {t}, and they may be kept for {i + 7} days." for i, t in enumerate(
        "ships birds stars bread clocks rivers chess glass trains maps wool volcanoes bridges tea whales radio".split(), 1))


def ask(m, n=48):
    r = post("/v1/chat/completions", dict(messages=m, max_tokens=n, enable_thinking=False))
    return r["choices"][0]["message"]["content"], r["usage"]["prompt_tokens_details"]["cached_tokens"], r["usage"]["prompt_tokens"]


def talk(*t):
    return [{"role": "system", "content": RULES}] + msgs(*t)


def test_system_prompt():
    """a new chat with the same system prompt does not read it again, and answers the same"""
    oai(COUNT, 4)
    q = talk("On which shelf are the books about chess? Answer with the number.")
    a, cached, total = ask(q)
    assert cached < 100 < total and "7" in a, (a, cached, total)
    b, cached, _ = ask(talk("How long may I keep a book about tea?"))
    assert cached > 300 and "21" in b, (b, cached)
    c, cached, _ = ask(q)
    assert cached > 300 and c == a, (a, c, cached)


def test_restart():
    """conversations kept on disk go on after a restart; a damaged file is removed and read again"""
    d = tempfile.mkdtemp(prefix="cache-", dir="tools/out/server")
    try:
        stop()
        start(["--cache-dir", d])
        m = talk("On which shelf are the books about chess? Answer with the number.")
        a = ask(m)[0]
        m2 = m + [{"role": "assistant", "content": a}, {"role": "user", "content": "And about whales?"}]
        b, _, total = ask(m2)
        oai(COUNT, 4)                                  # another conversation pushes it out of the model
        again, cached, _ = ask(m2)
        assert again == b and cached > 300, (b, again, cached)
        stop()
        files = [os.path.join(d, f) for f in os.listdir(d)]
        assert files and all(os.stat(f).st_mode & 0o777 == 0o600 for f in files) and os.stat(d).st_mode & 0o777 == 0o700, files
        start(["--cache-dir", d])
        again, cached, _ = ask(m2)
        assert again == b and cached == total, (b, again, cached, total)
        stop()
        for f in files:                                # one bit in the middle, and a file cut short
            with open(f, "r+b") as h:
                h.seek(os.path.getsize(f) // 2)
                x = h.read(1)[0]
                h.seek(-1, 1)
                h.write(bytes([x ^ 4]))
        os.truncate(files[0], os.path.getsize(files[0]) // 3)
        start(["--cache-dir", d])
        again, cached, _ = ask(m2)
        assert again == b and cached == 0, (b, again, cached)
        log = open(LOG).read()
        assert "damaged" in log
    finally:
        stop()
        shutil.rmtree(d)
        start()


def valid(v, s, root=None):
    """does v fit the JSON schema s? Only what the schemas below use"""
    root = root or s
    if "$ref" in s:
        return valid(v, root["$defs"][s["$ref"].rsplit("/", 1)[1]], root)
    if "anyOf" in s:
        return any(valid(v, x, root) for x in s["anyOf"])
    if "enum" in s:
        return v in s["enum"]
    t = s.get("type")
    if isinstance(t, list):
        return any(valid(v, dict(s, type=x), root) for x in t)
    if t == "object":
        p = s.get("properties", {})
        return isinstance(v, dict) and all(k in v for k in s.get("required", [])) and (not p or all(k in p for k in v)) and all(valid(x, p[k], root) for k, x in v.items() if k in p)
    if t == "array":
        return isinstance(v, list) and s.get("minItems", 0) <= len(v) <= s.get("maxItems", 1 << 30) and all(valid(x, s["items"], root) for x in v)
    kinds = dict(string=str, integer=int, number=(int, float), boolean=bool, null=type(None))
    return isinstance(v, kinds[t]) and (t in ("boolean",) or not isinstance(v, bool)) and (t != "string" or len(v) <= s.get("maxLength", 1 << 30))


text = lambda n: {"type": "string", "maxLength": n}
obj = lambda **p: {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}
FORMS = [
    ("Describe the city of Rome.", obj(name=text(40), country=text(40), population=dict(type="integer"), capital=dict(type="boolean"))),
    ("Give me three fruits with their colours.", dict(type="array", minItems=3, maxItems=3, items=obj(fruit=text(30), colour=dict(enum=["red", "green", "yellow", "orange", "blue"])))),
    ("Is this review good or bad: 'The soup was cold and the waiter rude.'", obj(mood=dict(enum=["good", "bad", "mixed"]), score=dict(type="number"), reason=text(120))),
    ("Tell me who wrote Faust and when they were born and died.", obj(author=text(40), born=dict(type="integer"), died=dict(type=["integer", "null"]), works=dict(type="array", maxItems=3, items=text(40)))),
    ("Draw a small family tree with a grandmother, one child and one grandchild.",
     {"$ref": "#/$defs/p", "$defs": {"p": obj(name=text(20), children=dict(type="array", maxItems=1, items={"$ref": "#/$defs/p"}))}}),
    ("Pick a shape and give its size.", obj(shape={"anyOf": [obj(kind=dict(enum=["circle"]), radius=dict(type="number")), obj(kind=dict(enum=["box"]), width=dict(type="number"), height=dict(type="number"))]})),
]


def test_json():
    """replies with a JSON schema always parse and fit; JSON_N = how many"""
    n = int(os.environ.get("JSON_N", 14))
    cut = 0
    for i in range(n):
        q, s = FORMS[i % len(FORMS)]
        b = dict(messages=msgs(q), temperature=[0, 0.7, 1.2][i // len(FORMS) % 3])
        if i % 4 < 2:
            r = post("/v1/chat/completions", dict(b, seed=i, max_tokens=300, enable_thinking=False, response_format=dict(type="json_schema", json_schema=dict(name="x", schema=s, strict=True))))["choices"][0]
            t, end = r["message"]["content"], r["finish_reason"]
        elif i % 4 == 2:
            r = post("/api/chat", dict(messages=b["messages"], think=False, stream=False, format=s, options=dict(seed=i, temperature=b["temperature"], num_predict=300)))
            t, end = r["message"]["content"], r["done_reason"]
        else:
            r = post("/v1/messages", dict(b, max_tokens=300, thinking=dict(type="disabled"), output_config=dict(format=dict(type="json_schema", schema=s))))
            t, end = r["content"][0]["text"], dict(max_tokens="length").get(r["stop_reason"], "stop")
        if end == "length":
            cut += 1
            continue
        assert valid(json.loads(t), s), (q, t)
    assert cut * 10 <= n, f"{cut} of {n} replies did not end"
    r = post("/v1/chat/completions", dict(messages=msgs("Name a colour and an animal."), max_tokens=120, enable_thinking=False, response_format=dict(type="json_object")))
    assert isinstance(json.loads(r["choices"][0]["message"]["content"]), dict), r
    r = post("/v1/chat/completions", dict(messages=msgs("What is 3 + 4?"), max_tokens=700, enable_thinking=True, response_format=dict(type="json_schema", json_schema=dict(schema=obj(sum=dict(type="integer"))))))
    c = r["choices"][0]
    assert c["finish_reason"] == "length" or json.loads(c["message"]["content"]) == {"sum": 7}, c
    e = post("/v1/chat/completions", dict(messages=msgs("Hi"), response_format=dict(type="json_schema", json_schema=dict(schema=dict(type="thing")))), want=400)
    assert "thing" in json.dumps(e), e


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
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))      # the finally below ends the server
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
