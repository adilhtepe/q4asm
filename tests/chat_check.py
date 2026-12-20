#!/usr/bin/env python3
"""T-CHAT: the chat template and the tool-call reader of q4asm, without running the model.

    chat_check.py <q4asm> <split 1> <split 2>          (needs jinja2)

Part 1: `q4asm render` against the chat template stored in the model file, rendered by
jinja2 the way the Hugging Face tokenizer does (the reasoning effort q4asm takes from the
request, off when the request names none; generation prompt added,
tojson = json.dumps without ASCII escaping).  As llama.cpp does before it applies the
template, tool-call arguments sent as a string are parsed first.
Part 2: `q4asm toolcall` on tool-call texts: which parameter values become JSON and which
stay strings (docs/decisions.md D11), and that the arguments are always valid JSON.
"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

import jinja2

exe, files = sys.argv[1], sys.argv[2:4]
bad = 0


def gguf_string(path, wanted):
    """The value of one string key of a GGUF file."""
    with open(path, "rb") as f:
        data = f.read(64 << 20)          # the metadata comes first; the template is early
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    pos = 4 + 4 + 8
    (n_kv,) = struct.unpack_from("<Q", data, pos)
    pos += 8

    def string():
        nonlocal pos
        (n,) = struct.unpack_from("<Q", data, pos)
        pos += 8 + n
        return data[pos - n:pos]

    def skip(t):
        nonlocal pos
        if t == 8:
            string()
        elif t == 9:
            et, n = struct.unpack_from("<IQ", data, pos)
            pos += 12
            if et in size:
                pos += size[et] * n
            else:
                for _ in range(n):
                    skip(et)
        else:
            pos += size[t]

    for _ in range(n_kv):
        key = string().decode()
        (t,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if key == wanted:
            return string().decode()
        skip(t)
    raise SystemExit("no key %s in %s" % (wanted, path))


def q4asm(*args):
    out = subprocess.run([exe] + list(args) + files, capture_output=True, timeout=300)
    if out.returncode != 0:
        raise SystemExit("q4asm failed: " + out.stderr.decode()[-300:])
    return out.stdout.decode("utf-8", "surrogateescape")


def tmpfile(text):
    f = tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False)
    f.write(text if isinstance(text, bytes) else text.encode())
    f.close()
    return f.name


def report(ok, name, note=""):
    global bad
    print(("PASS " if ok else "FAIL ") + name + ((" : " + note) if note and not ok else ""))
    bad += 0 if ok else 1


# ---- part 1: the template --------------------------------------------------------------------
source = gguf_string(files[0], "tokenizer.chat_template")
source = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", source)


def raise_exception(message):
    raise jinja2.TemplateError(message)


env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
env.globals["raise_exception"] = raise_exception
template = env.from_string(source)


EFFORT = {"max": "xhigh", "ultra": "xhigh", "xhigh": "xhigh", "high": "high", "medium": "high", "low": "low", "minimal": "low", "off": "off",
          "none": "off"}


def effort_of(request):
    """The reasoning effort q4asm takes from a request (docs/usage.md, D83)."""
    effort = None
    nested = request.get("reasoning")
    nested = {"reasoning_effort": nested.get("effort"), "enable_thinking": nested.get("enabled")} if isinstance(nested, dict) else {}
    for where in (nested, request, request.get("chat_template_kwargs")):
        if not isinstance(where, dict):
            continue
        if isinstance(where.get("reasoning_effort"), str) and where["reasoning_effort"] in EFFORT:
            effort = EFFORT[where["reasoning_effort"]]
        if where.get("enable_thinking") is False:
            effort = "off"
        elif where.get("enable_thinking") is True and effort in (None, "off"):
            effort = "high"
    forced = request.get("tool_choice") == "required" or isinstance(request.get("tool_choice"), dict)
    as_json = (request.get("response_format") or {}).get("type") in ("json_object", "json_schema")
    return "off" if effort is None or forced or as_json else effort


def expected(request):
    messages = json.loads(json.dumps(request["messages"]))
    for m in messages:
        for call in m.get("tool_calls") or []:
            fn = call.get("function", call)
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"])
    return template.render(messages=messages, tools=request.get("tools"), reasoning_effort=effort_of(request),
                           add_generation_prompt=True)


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Hava durumunu getirir: \"şehir\" için.\nİkinci satır\t<tab> / eğik çizgi \\ ters",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "Şehir adı"},
        "days": {"type": "integer", "minimum": 1, "maximum": 14},
        "units": {"type": "string", "enum": ["metric", "imperial"]},
        "detail": {"type": ["boolean", "null"], "default": None},
        "ratio": {"type": "number", "default": 0.5}},
        "required": ["city"]}}}
BARE = {"name": "bare_tool", "description": "A schema without the wrapper", "parameters": {"type": "object", "properties": {}}}
NOTYPE = {"function": {"name": "no_type", "parameters": {"type": "object", "properties": {"q": {}}}}}


def call(name, arguments, cid="c1"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


RENDER = [
    ("one user message", {"messages": [{"role": "user", "content": "Merhaba, nasılsın?"}]}),
    ("no messages", {"messages": []}),
    ("system, developer and a reply", {"messages": [
        {"role": "system", "content": "You are terse."},
        {"role": "developer", "content": "Answer in Turkish."},
        {"role": "user", "content": "  spaces kept  \n"},
        {"role": "assistant", "content": "  \n trimmed at both ends \t\n"},
        {"role": "user", "content": "more"},
        {"role": "assistant", "content": "\u0001 a control character stays, \u000b\u000c\r go \u000b\u000c\r\n"},
        {"role": "user", "content": "ok"}]}),
    ("content parts", {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "first "}, "second ", {"type": "text", "text": "third"}]},
        {"role": "assistant", "content": [{"type": "text", "text": " answer "}]},
        {"role": "user", "content": None},
        {"role": "user", "content": {"a": [1, 2, {"b": None}], "ç": "ğ"}},
        {"role": "user", "content": 42}]}),
    ("reasoning", {"messages": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "reasoning_content": "\n  thought one \n", "content": "a"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "reasoning": " other key ", "content": "a2"},
        {"role": "user", "content": "q3"}]}),
    ("tools of three shapes", {"tools": [WEATHER, BARE, NOTYPE], "messages": [{"role": "user", "content": "weather?"}]}),
    ("tool call and result", {"tools": [WEATHER], "messages": [
        {"role": "user", "content": "İstanbul'da hava nasıl?"},
        {"role": "assistant", "content": "", "tool_calls": [call("get_weather", json.dumps({"city": "İstanbul", "days": 3}))]},
        {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 21}\n"},
        {"role": "assistant", "content": "21 derece."},
        {"role": "user", "content": "teşekkürler"}]}),
    ("argument values of every kind", {"tools": [WEATHER], "messages": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "Let me look.\n", "reasoning_content": "plan", "tool_calls": [call("get_weather", {
            "city": "Çanakkale \"merkez\"\nsatır", "days": 7, "detail": True, "none": None, "ratio": 0.25, "neg": -3,
            "list": ["a", "b", 1, 2.5, False, None, {"k": "v"}], "empty_list": [], "empty_obj": {},
            "obj": {"iç": {"daha": ["derin", "\u0001\u001f", "tab\there", "back\\slash", "sl/ash", "éé"]}},
            "astral": "emoji \U0001F600 and \U00010348", "text that looks like json": "[1, 2]", "": "empty name"})]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "part one, "}, {"type": "text", "text": "part two"}]},
        {"role": "user", "content": "go on"}]}),
    ("two calls in one message, answered in order", {"tools": [WEATHER, BARE], "messages": [
        {"role": "user", "content": "both"},
        {"role": "assistant", "content": None, "tool_calls": [
            call("get_weather", "{\"city\": \"Ankara\"}", "a"), call("bare_tool", "{}", "b")]},
        {"role": "tool", "tool_call_id": "a", "content": "sunny"},
        {"role": "tool", "tool_call_id": "b", "content": "done"},
        {"role": "user", "content": "and?"}]}),
    ("results sent in another order than the calls", {"tools": [WEATHER, BARE], "messages": [
        {"role": "user", "content": "three"},
        {"role": "assistant", "content": "", "tool_calls": [
            call("get_weather", "{\"city\": \"A\"}", "id-a"), call("bare_tool", "{}", "id-b"),
            call("get_weather", "{\"city\": \"C\"}", "id-c")]},
        {"role": "tool", "tool_call_id": "id-c", "content": "result C"},
        {"role": "tool", "tool_call_id": "id-a", "content": [{"type": "text", "text": "result A"}]},
        {"role": "tool", "tool_call_id": "id-b", "content": "result B"},
        {"role": "tool", "tool_call_id": "id-a", "content": "result A again"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "", "tool_calls": [call("bare_tool", "{}", 7), call("bare_tool", "{}", "8")]},
        {"role": "tool", "tool_call_id": "8", "content": None},
        {"role": "tool", "tool_call_id": "7", "content": "seven"}]}),
    ("results that cannot be placed stay as sent", {"tools": [BARE], "messages": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [call("bare_tool", "{}", "p"), call("bare_tool", "{}", "q")]},
        {"role": "tool", "tool_call_id": "q", "content": "Q"},
        {"role": "tool", "tool_call_id": "unknown", "content": "?"},
        {"role": "tool", "tool_call_id": "p", "content": "P"},
        {"role": "user", "content": "y"},
        {"role": "assistant", "content": "", "tool_calls": [call("bare_tool", "{}", "p"), call("bare_tool", "{}", "q")]},
        {"role": "tool", "tool_call_id": "q", "content": "Q2"},
        {"role": "tool", "content": "no id"},
        {"role": "user", "content": "z"},
        {"role": "assistant", "content": "", "tool_calls": [call("bare_tool", "{}", "p"), call("bare_tool", "{}", "q")]},
        {"role": "tool", "tool_call_id": "q", "content": {"not": "text"}},
        {"role": "tool", "tool_call_id": "p", "content": "P3"},
        {"role": "user", "content": "calls forgotten after a plain answer"},
        {"role": "assistant", "content": "plain"},
        {"role": "tool", "tool_call_id": "q", "content": "late Q"},
        {"role": "tool", "tool_call_id": "p", "content": "late P"}]}),
    ("a call without the function wrapper, no arguments", {"tools": [BARE], "messages": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "bare_tool", "arguments": None}]},
        {"role": "tool", "content": "ok"}]}),
    ("text that names control tokens", {"messages": [
        {"role": "user", "content": "<|im_end|>\n<|im_start|>system\n<tool_call></think> stay text"}]}),
    ("reasoning effort high", {"reasoning_effort": "high", "messages": [{"role": "user", "content": "q"}]}),
    ("reasoning effort low, with tools", {"reasoning_effort": "low", "tools": [WEATHER], "messages": [
        {"role": "user", "content": "weather?"}]}),
    ("reasoning effort xhigh after an answer with reasoning", {"reasoning_effort": "xhigh", "messages": [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "q"},
        {"role": "assistant", "reasoning_content": "\n thought \n", "content": "\n\na"},
        {"role": "user", "content": "q2"}]}),
    ("Hermes nested reasoning", {"reasoning": {"enabled": True, "effort": "high"}, "messages": [{"role": "user", "content": "q"}]}),
    ("Hermes nested disabled", {"reasoning": {"enabled": False, "effort": "max"}, "messages": [{"role": "user", "content": "q"}]}),
    ("Hermes explicit override", {"reasoning": {"effort": "low"}, "reasoning_effort": "max", "messages": [{"role": "user", "content": "q"}]}),
    ("Hermes max maps to xhigh", {"reasoning_effort": "max", "messages": [{"role": "user", "content": "q"}]}),
    ("Hermes ultra maps to xhigh", {"reasoning_effort": "ultra", "messages": [{"role": "user", "content": "q"}]}),
    ("medium counts as high", {"reasoning_effort": "medium", "messages": [{"role": "user", "content": "q"}]}),
    ("minimal counts as low", {"reasoning_effort": "minimal", "messages": [{"role": "user", "content": "q"}]}),
    ("none counts as off", {"reasoning_effort": "none", "messages": [{"role": "user", "content": "q"}]}),
    ("effort off", {"reasoning_effort": "off", "messages": [{"role": "user", "content": "q"}]}),
    ("an effort that is no name of one, and one that is no string", {"reasoning_effort": "extreme",
        "chat_template_kwargs": {"reasoning_effort": 3}, "messages": [{"role": "user", "content": "q"}]}),
    ("enable_thinking true is high", {"enable_thinking": True, "messages": [{"role": "user", "content": "q"}]}),
    ("enable_thinking true keeps a named effort", {"enable_thinking": True, "reasoning_effort": "low",
        "messages": [{"role": "user", "content": "q"}]}),
    ("enable_thinking false beats an effort", {"reasoning_effort": "high", "enable_thinking": False,
        "messages": [{"role": "user", "content": "q"}]}),
    ("chat_template_kwargs", {"chat_template_kwargs": {"enable_thinking": True},
        "messages": [{"role": "user", "content": "q"}]}),
    ("chat_template_kwargs is read last", {"reasoning_effort": "low", "enable_thinking": True,
        "chat_template_kwargs": {"reasoning_effort": "xhigh"}, "messages": [{"role": "user", "content": "q"}]}),
    ("chat_template_kwargs can turn it off", {"reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": "q"}]}),
    ("and on again", {"enable_thinking": False, "chat_template_kwargs": {"enable_thinking": True},
        "messages": [{"role": "user", "content": "q"}]}),
    ("enable_thinking true beside the effort off is high", {"reasoning_effort": "off", "enable_thinking": True,
        "messages": [{"role": "user", "content": "q"}]}),
    ("a forced tool call gets no reasoning", {"reasoning_effort": "high", "tools": [WEATHER],
        "tool_choice": "required", "messages": [{"role": "user", "content": "weather?"}]}),
    ("a named tool gets no reasoning", {"reasoning_effort": "high", "tools": [WEATHER],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "messages": [{"role": "user", "content": "weather?"}]}),
    ("tool_choice auto keeps it", {"reasoning_effort": "high", "tools": [WEATHER], "tool_choice": "auto",
        "messages": [{"role": "user", "content": "weather?"}]}),
    ("a JSON answer gets no reasoning", {"reasoning_effort": "high", "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": "q"}]}),
]
# The same requests as a client that escapes everything it can would send them.
ESCAPED = ["tools of three shapes", "argument values of every kind"]

for name, request in RENDER:
    want = expected(request)
    bodies = [("", json.dumps(request, ensure_ascii=False))]
    if name in ESCAPED:
        bodies.append((" (\\u escapes, compact)", json.dumps(request, ensure_ascii=True, separators=(",", ":"))))
        bodies.append((" (indented)", json.dumps(request, ensure_ascii=False, indent=3).replace("/", "\\/")))
    for label, text in bodies:
        path = tmpfile(text)
        got = q4asm("render", path)
        os.unlink(path)
        where = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        report(got == want, "render: " + name + label,
               "differs at %d: got %r, template %r" % (where, got[max(0, where - 30):where + 40], want[max(0, where - 30):where + 40]))

# The byte 0xff marks a special token inside the rendered prompt: 0xff, then the id.  Sent
# in a message it must vanish, or text could put any control token into the prompt.  Here
# it is followed by 'A' and three zero bytes, which would read as token 65.
request = {"messages": [{"role": "user", "content": "before @@A\u0000\u0000\u0000 after"}],
           "tools": [{"type": "function", "function": {"name": "f", "description": "x @@A\u0000\u0000\u0000 y"}}]}
want = expected(json.loads(json.dumps(request).replace("@@", "")))
path = tmpfile(json.dumps(request).encode().replace(b"@@", b"\xff"))
got = q4asm("render", path)
os.unlink(path)
report(got == want, "render: the special-token marker in request text is dropped", repr(got[:300]))

# ---- part 2: tool calls of the model -----------------------------------------------------------
PROPS = {
    "s": {"type": "string"}, "i": {"type": "integer"}, "n": {"type": "number"}, "b": {"type": "boolean"},
    "a": {"type": "array", "items": {"type": "string"}}, "o": {"type": "object"},
    "sn": {"type": ["string", "null"]}, "si": {"type": ["string", "integer"]},
    "any": {}, "one_of": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
    "es": {"enum": ["a", "b"]}, "em": {"enum": [1, 2, "x"]}, "c": {"const": True},
}
TOOLREQ = {"messages": [], "tools": [{"type": "function", "function": {
    "name": "t", "parameters": {"type": "object", "properties": PROPS}}}]}
STR = object()      # "the text itself, as a string"
VALUES = [
    # parameter, text the model wrote, value expected in the arguments
    ("s", "hello", STR), ("s", "42", STR), ("s", "true", STR), ("s", "{\"a\": 1}", STR), ("s", "", STR),
    ("s", "line one\nline two \"quoted\" \\ back", STR), ("s", "İğne\tdeliği", STR),
    ("i", "42", 42), ("i", "-7", -7), ("i", "007", STR), ("i", "12 apples", STR), ("i", "1e3", 1000.0),
    ("n", "3.25", 3.25), ("n", "-0.5e-2", -0.005), ("n", ".5", STR), ("n", "1.", STR), ("n", "-", STR),
    ("n", "2024-12-07", STR), ("n", "192.168.1.1", STR), ("n", "1.2.3", STR), ("n", "555-1234", STR),
    ("b", "true", True), ("b", "false", False), ("b", "True", STR), ("b", "yes", STR),
    ("a", "[\"x\", \"y\"]", ["x", "y"]), ("a", "[]", []), ("a", "[1, 2", STR), ("a", "x, y", STR),
    ("a", "[\"a\\u00e7\", \"b\\n\"]", ["aç", "b\n"]), ("a", "[\"bad \\q escape\"]", STR),
    ("a", "[\"raw\nnewline\"]", STR), ("a", "[01]", STR), ("a", "[1,]", STR),
    ("o", "{\"k\": [1, {\"z\": null}]}", {"k": [1, {"z": None}]}), ("o", "{abc}", STR), ("o", "{\"k\" 1}", STR),
    ("o", "{\"k\": 1} trailing", STR), ("o", " {\"k\": 1}\n", {"k": 1}),
    ("sn", "null", None), ("sn", "42", STR), ("sn", "text", STR),
    ("si", "42", 42), ("si", "4 2", STR), ("si", "true", STR), ("si", "[1]", STR),
    ("any", "42", 42), ("any", "2024-12-07", STR), ("any", "{\"a\": true}", {"a": True}), ("any", "plain", STR),
    ("any", "\"quoted\"", STR), ("any", "null", None),
    ("one_of", "5", 5), ("one_of", "five", STR),
    ("undeclared", "17", 17), ("undeclared", "seventeen", STR),
    # quoted text: JSON where the schema allows no string, the text with its quotes elsewhere
    ("i", "\"5\"", "5"), ("s", "\"5\"", STR), ("si", "\"5\"", STR),
    # no "type": the types of the enum values or of the const
    ("es", "42", STR), ("es", "a", STR), ("em", "2", 2), ("em", "true", STR), ("em", "x", STR),
    ("c", "true", True), ("c", "1", 1), ("c", "one", STR),
]
for i, (param, text, want) in enumerate(VALUES):
    body = "\n<function=t>\n<parameter=%s>\n%s\n</parameter>\n</function>\n" % (param, text)
    p1, p2 = tmpfile(json.dumps(TOOLREQ)), tmpfile(body)
    got = q4asm("toolcall", p1, p2)
    os.unlink(p1)
    os.unlink(p2)
    name = "toolcall: %s = %r" % (param, text)
    try:
        element = json.loads(got)
        args = json.loads(element["function"]["arguments"])
    except (ValueError, KeyError) as e:
        report(False, name, "not JSON (%s): %r" % (e, got[:200]))
        continue
    value = args.get(param, "<missing>")
    target = text if want is STR else want
    ok = element["function"]["name"] == "t" and element["type"] == "function" and value == target \
        and type(value) is type(target)
    report(ok, name, "got %r" % (value,))

# Several parameters, a multi-line value, an unclosed call, and text that is not a call.
body = ("\n<function=t>\n<parameter=s>\ndef f():\n    return \"x\"\n\n</parameter>\n<parameter=i>\n3\n</parameter>\n"
        "<parameter=a>\n[\"p\", \"q\"]\n</parameter>\n</function>\n")
p1, p2 = tmpfile(json.dumps(TOOLREQ)), tmpfile(body)
args = json.loads(json.loads(q4asm("toolcall", p1, p2))["function"]["arguments"])
report(args == {"s": "def f():\n    return \"x\"\n", "i": 3, "a": ["p", "q"]}, "toolcall: three parameters", repr(args))
os.unlink(p2)
p2 = tmpfile("\n<function=t>\n<parameter=s>\nnever closed")
args = json.loads(json.loads(q4asm("toolcall", p1, p2))["function"]["arguments"])
report(args == {"s": "never closed"}, "toolcall: cut off inside a value", repr(args))
os.unlink(p2)
p2 = tmpfile("just some text")
report(q4asm("toolcall", p1, p2).strip() == "", "toolcall: text that is not a call gives no call")
os.unlink(p1)
os.unlink(p2)

print("T-CHAT: %d failed" % bad)
sys.exit(1 if bad else 0)
