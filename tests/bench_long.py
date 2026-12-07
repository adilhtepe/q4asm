# One request with a long prompt (the project's own documents), temperature 0, twice:
# the second run shows generation alone, the prompt coming from the prefix cache.
import json, sys, time, urllib.request
port = sys.argv[1]
text = open('docs/decisions.md').read() + open('docs/plan.md').read() + open('SPEC.md').read()
text = text[:int(sys.argv[2])]
def ask(name, content, n):
    req = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": n,
           "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time(); first = None; usage = None
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port,
                               json.dumps(req).encode(), {"Content-Type": "application/json"}), timeout=1800)
    for line in r:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        d = json.loads(line[6:])
        if d.get("choices") and first is None:
            dl = d["choices"][0].get("delta") or {}
            if dl.get("content") or dl.get("reasoning_content"):
                first = time.time()
        usage = d.get("usage") or usage
    t1 = time.time()
    pt, ct = usage["prompt_tokens"], usage["completion_tokens"]
    print("%-8s prompt %5d tok in %6.1f s (%5.1f t/s)   generation %3d tok %5.1f t/s" %
          (name, pt, first - t0, pt / (first - t0), ct, (ct - 1) / (t1 - first)), flush=True)
q = "Here are the notes of a project:\n\n" + text + "\n\nExplain to a newcomer, in about 250 words, what was decided and why."
ask("cold", q, 300)
ask("cached", q, 300)
