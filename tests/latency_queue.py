import concurrent.futures as cf, json, urllib.request,time,sys
port=sys.argv[1]
start=time.monotonic()
def run(i):
    ids=['alpha','beta','charlie','delta','echo']
    content=(' test' * [2400,2700,20,0,0][i])+'\nReply only with the word '+ids[i]+'.'
    msg=dict(model="qwen4-35b-a3b",messages=[dict(role="user",content=content)],temperature=0,reasoning_effort='none',max_tokens=8)
    raw=json.dumps(msg).encode()+b' '*[67000,68000,35000,0,0][i]
    request=urllib.request.Request('http://127.0.0.1:'+port+'/v1/chat/completions',data=raw,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=220) as r:
        j=json.load(r)
    answer=j['choices'][0]['message']['content']
    elapsed=time.monotonic()-start
    print(i,round(elapsed,2),j['usage']['prompt_tokens_details'],repr(answer),flush=True)
    return elapsed,answer
with cf.ThreadPoolExecutor(5) as pool:
    jobs=[]
    for i in range(5):
        jobs.append(pool.submit(run,i))
        time.sleep(.4)
    got=[j.result() for j in jobs]
assert got[3][0] < got[4][0] < min(a[0] for a in got[:3]),got
for i in range(5):
    assert got[i][1]==run(i)[1]
print('queue PASS')
