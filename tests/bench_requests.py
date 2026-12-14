# Three requests through the server, temperature 0, timed at the client.  The prompt figure
# is the prompt's tokens over the time to the first token, so it holds the first round of
# generation; the generation figure is the tokens after the first over the time after it.
# A first round that verifies several drafts makes the first figure smaller and the second
# larger: compare builds or options by the server's own line ("generated N tokens in M ms",
# all tokens over the time from the end of the prompt) or by the whole request.
import json, sys, time, urllib.request
port = sys.argv[1]
code = open('tests/serve_run.py').read()
def ask(name, content, n):
    req = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": n,
           "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time(); first = None; usage = None; timings = None
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port,
                               json.dumps(req).encode(), {"Content-Type": "application/json"}))
    for line in r:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        d = json.loads(line[6:])
        if d.get("choices") and first is None and (d["choices"][0].get("delta") or {}).get("content"):
            first = time.time()
        usage = d.get("usage") or usage
        timings = d.get("timings") or timings
    t1 = time.time()
    pt, ct = usage["prompt_tokens"], usage["completion_tokens"]
    print("%-10s prompt %4d tok %5.1f t/s   generation %3d tok %5.1f t/s   whole %6.2f s" %
          (name, pt, pt / (first - t0), ct, (ct - 1) / (t1 - first), t1 - t0), flush=True)
for k in range(int(sys.argv[2])):
    ask("rewrite", "Here is a Python file:\n\n```python\n" + code + "```\n\nRewrite the whole file with one change: rename the variable `status` to `result` everywhere. Output only the file.", 400)
    ask("new code", "Write a Python function that parses an ISO 8601 date string without using libraries, with comments.", 220)
    ask("turkish", "Yapay zekanın eğitimdeki rolü hakkında üç paragraflık bir yazı yaz.", 220)
