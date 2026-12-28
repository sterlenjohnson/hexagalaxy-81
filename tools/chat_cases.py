"""Render test conversations with the chat templates stored in the model files, for tools/test_chat.c.
usage: python3 tools/chat_cases.py QWEN4.gguf GEMMA_E4B.gguf GEMMA_12B.gguf DORY.gguf INKLING.gguf > tools/data/chat_cases.json   (needs jinja2)"""
import json, struct, sys
import jinja2
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

class Generation(Extension):                     # {% generation %} only marks text for training
    tags = {"generation"}
    def parse(self, p):
        next(p.stream); return p.parse_statements(["name:endgeneration"], drop_needle=True)

def template(path):
    T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    with open(path, 'rb') as f:
        rd = lambda c: struct.unpack('<' + c, f.read(struct.calcsize('<' + c)))
        st = lambda: f.read(rd('Q')[0])
        f.read(8); _, nk = rd('QQ')
        for _ in range(nk):
            k = st().decode(); t, = rd('I')
            if t == 8: v = st()
            elif t == 9:
                et, n = rd('IQ')
                if et == 8: [st() for _ in range(n)]
                else: f.read(struct.calcsize('<' + T[et]) * n)
            else: rd(T[t])
            if k == 'tokenizer.chat_template': return v.decode()

env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, 'jinja2.ext.loopcontrols'])
env.filters['tojson'] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
def fail(m): raise jinja2.exceptions.TemplateError(m)
env.globals['raise_exception'] = fail

u = lambda t: {"role": "user", "content": t}
a = lambda t, **k: dict({"role": "assistant", "content": t}, **k)
s = lambda t: {"role": "system", "content": t}
call = lambda i, n, **k: {"id": i, "type": "function", "function": {"name": n, "arguments": k}}
res = lambda i, t: {"role": "tool", "tool_call_id": i, "content": t}
weather = {"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city", "parameters": {"type": "object", "properties": {
    "city": {"type": "string", "description": "Name of the city, for example Köln"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}, "days": {"type": "integer"}}, "required": ["city"]}}}
book = {"type": "function", "function": {"name": "book_trip", "description": "Books a trip", "parameters": {"type": "object", "properties": {
    "stops": {"type": "array", "description": "Places on the way", "items": {"type": "object", "properties": {"place": {"type": "string"}, "nights": {"type": "number", "description": "Nights to stay"}}, "required": ["place"]}},
    "tags": {"type": "array", "items": {"type": "string"}},
    "Contact": {"type": "object", "description": "Who travels", "properties": {"name": {"type": "string"}, "adult": {"type": "boolean"}}, "required": ["name", "adult"]}}, "required": ["stops", "Contact"]}}}
now = {"type": "function", "function": {"name": "now", "description": "The time", "parameters": {"type": "object", "properties": {}}}}
talks = {
    "one": ([u("Hello, who are you?")], None),
    "turns": ([s("Be brief."), u("Name a river."), a("The Rhine."), u("Another \"one\"?\n\n- list\n- it"), a("The Danube."), u("Thanks & bye <b>")], None),
    "thoughts": ([u("2+2?"), a("4", reasoning_content="Easy: 2+2 is 4."), u("3+3?")], None),
    "tools": ([s("Use the tools."), u("Weather in Köln?")], [weather, book, now]),
    "called": ([u("Weather in Köln and Rome?"), a("", tool_calls=[call("a1", "get_weather", city="Köln", days=2), call("a2", "get_weather", city="Rome", unit="celsius")]), res("a1", "14 degrees"), res("a2", "{\"temp\": 21}")], [weather]),
    "answered": ([u("Weather in Rome?"), a("I will look.", reasoning_content="A tool is needed.", tool_calls=[call("b1", "get_weather", city="Rome")]), res("b1", "21 degrees"), a("It is 21 degrees."), u("Book it."),
                  a("", tool_calls=[call("b2", "book_trip", stops=[{"place": "Rome", "nights": 2.5}], tags=["sun", "old"], Contact={"name": "Ada", "adult": True})]), res("b2", "done")], [weather, book]),
}
out = []
for kind, path in enumerate(sys.argv[1:]):
    t = env.from_string(template(path)); model = ["qwen4", "gemma", "gemma12", "dory", "inkling"][kind]
    for name, (msgs, tools) in talks.items():
        for think in (0, 1):
            k = {"reasoning_effort": "high" if think else "none"} if model == "inkling" else {"enable_thinking": bool(think)}
            want = t.render(messages=msgs, tools=tools, add_generation_prompt=True, bos_token="<bos>", **k)
            out.append({"model": model, "talk": name, "think": think, "messages": msgs, "tools": tools, "want": want})
print("[\n" + ",\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n]")
