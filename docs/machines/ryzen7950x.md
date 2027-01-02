# The Ryzen 9 7950X

The record of the machine the AVX-512 kernels were written and measured on (2026-12-26,
[D101](../decisions.md#d101), [D102](../decisions.md#d102); 2026-12-28, [D111](../decisions.md#d111)). It owns the numbers it quotes.

Until [D107](../decisions.md#d107) (2026-12-28) the program was named q4asm. What was found, measured
or verified before that day stands on this page under that name, as it was written: `q4asm`,
`q4asm-macemu` and `Q4ASM_ISA` in such a record are `inferasm`, `inferasm-macemu` and `INFERASM_ISA` now.

## The machine

| | |
|---|---|
| Processor | AMD Ryzen 9 7950X (Zen 4): 16 cores, 32 hardware threads, 64 MB L3 in two halves |
| Vector instructions | AVX2, FMA, F16C, AVX-512 (F, DQ, BW, VL, VNNI and others). No AVX-VNNI: `vpdpbusd` exists in the EVEX form only, so before D101 the program took the AVX2 kernels here |
| Memory | 62,368 MiB, one memory node |
| Use | A shared server: containers and other sessions run beside the engine. The load average was 7 to 11 during the measurements |

## What the program takes

`./q4asm env`: `processor: AVX2 and AVX-512 with VNNI`, `kernels: avx512 (zk_zen4.s,
kfile.inc)`, 16 threads, `cpus: 0 .. 7 16 .. 23 | 8 .. 15 24 .. 31`: a half on each chiplet. The expert stacks stay in the mapped file.

## Measured

Model: Unsloth's `Qwen4-35B-A3B-UD-Q4_K_XL`. Millions of time-stamp cycles, whole run;
the prompt is 512 random token ids, `-b 64 fwd`; three rounds, the middle one.

| | `Q4ASM_ISA=avx2` | `avx512` | |
|---|---|---|---|
| Prompt, 8 threads | 25,227 | 16,660 | 1.51 times as fast |
| Prompt, 16 threads | 14,635 | 10,228 | 1.43 times |
| of it the Q8_0 rows, 8 threads | 10,651 | 5,198 | 2.05 times |
| `-s 0 gen 60`, 8 threads (one round) | 18,794 | 18,691 | the same: the memory is the limit |

The first form of the Q8_0 kernel, on rows in the order of the file, needed 8,673 for the
rows and 20,135 for the prompt with 8 threads; storing eight blocks in turn gave the rest.

Generation (D102), `-t 8 -s gain -F data/draft-ids.txt serve`, temperature 0, nine requests of
at most 140 tokens, the server's own figures in tokens a second; the answers are the same in all rows:

| | Turkish | code | English | JSON | all |
|---|---|---|---|---|---|
| Eight cores of one chiplet (before) | 28.4 | 38.2 | 34.1 | 44.2 | 32.7 |
| Four of each | 32.6 | 43.6 | 39.0 | 51.5 | 37.6 |
| and the thresholds of this machine | 33.8 | 48.3 | 42.2 | 53.9 | 39.7 |
| Nine other requests, before | 34.1 | 38.9 | 28.7 | 37.7 | 35.0 |
| the same, after | 39.1 | 48.1 | 34.1 | 46.8 | 41.5 |

With the engine of the development server merged in ([D103](../decisions.md#d103)), the two sets again,
four cores of each chiplet: 38.6 before and 40.1 after, 42.1 before and 42.7 after.

The memory gives 69 to 71 GB/s to 8, 12 or 16 threads (`tools/membw.c`), with and without
2 MB pages. A prompt of 512 tokens with `-b 128`: 16,296 with 8 threads, 11,691 with 12,
9,577 with 16.

## The second time, 2026-12-28 (D111)

The build before is that of [D109](../decisions.md#d109), the build after that of
[D111](../decisions.md#d111). Other programs used 10 to 25 of the 32 hardware threads all the
time, so the builds ran in turn, and the best run is given beside the middle one. Millions of
time-stamp cycles:

| | Before | After | |
|---|---|---|---|
| A prompt of 489 tokens of Turkish text, `-b 128 fwd`, 16 threads, without the output layer; 8 runs each | 8,313 (8,959) | 6,824 (7,374) | -17.9% (-17.7%) |
| The same, 12 threads, more load on the machine; 3 runs each | 15,176 (15,885) | 11,873 (12,062) | -21.8% (-24.1%) |
| `-s gain gen 40`, 16 threads; 7 runs each | 8,315 (9,505) | 8,196 (9,248) | the same within the spread |

A request of the shape the server gets here (invented texts: 388 tokens, 128 of them new, 9 tokens of
answer, temperature 0), with the build before, by the number of threads, in the middle of 16 requests, the better of two
rounds:

| `-t` | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|
| ms | 818 | 626 | 541 | 768 | 1,238 |

16 threads, one a core, are the best; the second hardware threads make it slower. The answers are the same in all runs.

**A model that has left the memory.** The disk of the model file (Kingston KC3000) gives 7.4 GB/s from
four reads at a time on; one `madvise` reads 128 KiB. The page cache of the server's own scope was
taken back with `memory.reclaim`, and the requests above asked, the first three in seconds:

| | First | Second | Third |
|---|---|---|---|
| Before; 7 runs | 3.2 to 5.4 | 1.7 to 3.6 | 0.6 to 1.7 |
| After, the experts of the pass asked for and no helper; 2 runs | 2.8, 3.4 | 1.8, 2.2 | 0.6, 0.8 |
| After, with the helper; 1 run | 3.1 | 0.9 | 0.5 |

The helpers start at most once a minute, and the server had started them while it loaded: for the last
row that limit was 1 s. So the gain is in the requests behind the first more than in the first, and the runs are
few. They are of the build before the review; the form that went into `main` was not timed with the model, since
the live server had the same file in use by then. With 4 GB of private
memory in the swap the first request took 9.7 and 10.8 s before; after was not measured in that state, since
pushing the memory out takes a minute and slows the other programs. A program of its own that brought 1 GiB back from
the swap with 16 threads took 2.3 s by page faults and 1.8 to 1.9 s when all was asked for first.

The service of this machine runs the build of D111 (`1e249455a650e6ff`) since 2026-12-28, with `-t 16` in place of
`-t 12`, in a container with a memory limit of 32 GB and no swap. Right after the start, six short made-up requests
of 169 to 179 tokens took 0.77 to 0.85 s each: 0.59 to 0.65 s for the prompt, 0.17 to 0.19 s for 8 tokens. The same
requests were not timed on the build before.

## The third time, 2026-12-28 (D112)

The request was generation at 100 tokens a second. What the machine gives, on the build of
[D111](../decisions.md#d111), with other programs on 10 to 30 of the 32 hardware threads (the load average
was 10 to 33):

| | |
|---|---|
| The memory, 8 threads that only read (`tools/membw.c`) | 70.8 GB/s |
| Plain decoding, `-t 16 -s 0 gen 120`: 137 passes | 232.7 million cycles a pass: 19.3 passes a second; 2.97 GB a pass, 57.5 GB/s |
| With drafts, `-s gain -F data/draft-ids.txt gen`, 200 tokens (the time of 240 less that of 40) | Turkish prose 33.7 tokens a second, a Python module 51.6 |
| Two sequences in one pass, `-s 0 gen2`, 200 tokens each | 23.4 tokens a second for both together |

A pass with more positions, `-t 16 -b N fwd` over 256 tokens of English text, the engine's total in millions
of cycles (the output layer is computed for the last position of a batch):

| Positions a pass | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| All 256 tokens | 28,467 | 17,343 | 11,709 | 8,241 | 6,540 |
| A pass, ms | 99 | 120 | 163 | 229 | 363 |
| Positions a second | 40 | 66 | 98 | 140 | 176 |

So 24 passes a second is the bound for one token a pass, and a token with 15 drafts that are all right
would give 98 tokens a second: one answer of new text at 100 is not within the memory of this machine.
Many answers at a time would be (32 positions a pass, 140 a second), but the engine computed two requests at
a time then (four since [D165](../decisions.md#d165)) and the service here has had none at the same time (`passes for two requests: 0` in its log).

**The short answers of the service** ([D112](../decisions.md#d112)). Its log (the numbers only): 173 requests,
132 with an answer of 8 or 9 tokens, 114 of them 9 tokens, in 179 ms in the middle; of 63 prompts that
followed one of the same length, 61 got an answer of the same length. A server of its own beside the live
one, `-t 16 -s gain -F data/draft-ids.txt`, 16 made-up messages in the request of the service's bridge
(`{"karar": "evet"}` or `{"karar": "hayır"}`, 8 tokens), the server's own figures, the build of D111 and
that of D112 in turn, the answers the same in every run:

| The order of the requests | Build of D111 | This build | Answers in one round |
|---|---|---|---|
| As in the log of the service: one answer four times in five, every request twice; 64 answers, three times in turn | 48.1 to 48.2 | 86.2 to 86.5 | 57 of 64 each time (the build of D111: 4 of 64, counted in the first of the three) |
| Every request twice, the two answers in turn; 64 answers | 35.3 | 83.0 | 60 of 64 |
| The two answers in turn; 32 answers | 35.2 | 63.4 | 29 of 32 |
| Drawn at random; 64 answers | 35.7 | 50.7 | 37 of 64 |

Tokens a second, all tokens of the answers over the time the server gives for them. During the last three
rows other programs took more of the machine (a prompt took 810 ms in the middle where it took 577), in the
second row only while the build of D111 ran: the count of the answers in one round does not depend on that,
the times do.

A whole answer in one round takes 83 to 97 ms, 84 in the middle (95 tokens a second), where two or three
rounds took 169 to 171 in the middle; an answer that was guessed wrong takes 147 to 150 ms. The time of the
prompt is as it was (575 to 581 ms in the middle with both builds), and 64 requests take 25.5 to 25.6 s at
the client where they took 30.2 to 30.3.

Answers of 9 tokens, as most of the service's are: the same requests with other options
(`{"karar": "istek"}`, 8 tokens, or `{"karar": "istek değil"}`, 9), the order of the first row, 56 of the 64
answers of 9 tokens, the two builds three times in turn while other programs used the machine (a prompt took
725 to 748 ms in the middle). All answers: 64.0 to 66.1 tokens a second where the build of D111 gave 37.2 to
38.1, the answers the same. Of the 56 answers of 9 tokens 54 were one round each time, with the build of D111
none; such an answer took 122 to 125 ms in the middle and 98 at best, where the build of D111 took 238 to
241. So these do not reach 100 tokens a second either: 9 tokens in one round were 92 a second at best.

**In the service itself.** The build of D112 was installed on 2026-12-28 at 18:03, after the user had said so,
the way the start script of the service says: the engine built in its source directory (the same bytes as the
build that was checked), copied beside the running one, and the container made again. The service was away
for half a minute. Its log before and after, the numbers only:

| | Build of D111 | Build of D112 |
|---|---|---|
| Requests in the log | 303 | 60, the first after the start |
| Answers of 9 tokens | 206 | 52 |
| of them in one round | 0 | 50 |
| An answer of 9 tokens, in the middle | 176 ms | 92 ms: 98 tokens a second |
| Those that took more than a second | 11 | 4 |
| The others | 147 to 983 ms; 41.5 tokens a second over all of them | 90 to 194 ms; 94.6 tokens a second |

The lines of the 90 ms read `generated 9 tokens in 90 ms = 100.0 tokens/s`. The four slow answers (2.4 to 3.0 s,
behind prompts of 3 to 132 s) came while a second engine ran on the machine with 14 processors, in the minutes
of the measurement in the paragraph above: the service has the smallest share of the processors by its
group, and waited 65% of the time then by the pressure figure of that group. Its memory was not short. The
log of the build of D111 is kept in `~/inferasm-hedef/build/live-d111.log` on the machine, that of the first
hour of D112 beside it.

## The fourth time, 2026-12-28 (D114)

The request became 125 tokens a second; the service gave its answers of 9 tokens in 92 ms, 98 a second. A
round of nine positions is a pass of its own, and by `fwd -b` a pass of 4 positions takes 99 ms here, one of 8
takes 120 and one of 16 takes 163: about 75 ms of a pass belong to no position. So the answer that is expected
is verified in the last batch of its prompt, which pays those anyway ([D114](../decisions.md#d114)).

Measured with a server of its own for each build (`-t 16 -s gain -F`, the lowest priority), the build of D112
(`9280815a9cbc5fbc`) and the new one (`0457d60071ce1c7e`) in turn, twice, on a machine that did little else (a
load average of 3 to 4 before). The requests are as long as the service's: a system text of 394 tokens that
every request has, and a message of 90 to 270 tokens; answers `{"karar": "istek"}` (8 tokens) and
`{"karar": "istek değil"}` (9). The answers were the same in every run.

*The order of the service's own log.* The log of the service since the build of D112 was installed has 60
short answers and no request twice: five of 8 tokens, 52 of 9, three others. The same order here, every prompt
a new one:

| | Build of D112 | Build of D114 |
|---|---|---|
| All 60 answers, by the server's lines | 93.8 and 94.8 tokens a second | 150.8 and 150.5 |
| Answers that came with their prompt | none | 43 |
| Such an answer of 9 tokens, by the server's line | 90 ms | 34 ms in the middle, 28 to 75 |
| The same requests, prompt and answer | 710 and 692 ms in the middle | 617 and 619 ms |
| The answer by what the request takes more than the prompt alone took before | 90 ms | 24 and 27 ms |
| The other 17 answers | 90 ms in the middle | 90 and 91 ms |
| A guess that was wrong (2 of the 60), the answer | 147 and 172 ms | 168 to 214 ms |
| The 60 requests, prompt and answer | 44.7 and 44.5 s | 41.8 s |

The first twelve answers are rounds of their own: five answers of the other kind, then the guesses have to be
right six times before one is made with a prompt. What the server writes for such an answer is the share of
the answer's tokens in the batch by their number (9 of 120 tokens), which is more than they cost: a position
takes about 5 ms and no part of the 75.

*Every request twice, one answer in four another one* (64 requests, the order of the third time):

| | Build of D112 | Build of D114 |
|---|---|---|
| All answers | 89.7 and 90.3 tokens a second | 112.3 |
| Of the 32 new prompts, the answer with the prompt | none | 11; 31 ms in the middle where it was 89 |
| Of the 32 requests asked again, the answer without a pass | none | 14; the other 18 take 95 ms as before |
| A guess that was wrong and was made with the prompt | 172 ms | 369 to 424 ms |
| The 64 requests, prompt and answer | 27.4 and 27.7 s | 26.0 s |

Here a guess is wrong once in four times and the guard (four right guesses in five lately) holds two answers
in three back; what it lets through and is wrong costs a batch of the prompt again.

**What these runs cost the service.** A check of this step was stopped while its server answered a request
(19:14); the server did not end and ran for 19 minutes beside the measurements, three engines at times. The
machine went into its swap (41 GB), the load average reached 43, and the service took 244 s for a prompt of
4829 tokens and 217 s for the 892 tokens of its answer, 4.1 a second, in that time. The server was ended by
its process id at 19:34; a minute later the machine was idle again. The numbers above are from after that.
The script that runs the checks on this machine (`~/inferasm-hedef/build/checks3.sh`, not a part of the
repository) now gives each a time limit and stops what it leaves behind by its process group; the checks
themselves have no such limit.

With the sources of [D113](../decisions.md#d113) under this step the build is `a80c6e77a3ede969`; the order of the
service's log once more with it: 94.3 tokens a second with the build of D112 and 151.7 with it, 43 answers with
their prompt, the answers the same.

**Installed in the service** at 20:34 the same day, when the user had said so, the way its start script says;
the container was healthy 34 s later. The binary is the one that was checked here, byte for byte, and the build
of D112 is kept at `~/inferasm-hedef/inferasm-d112`. The service had no request of its own in the minutes after,
so these are made-up requests through its bridge (`kopru.py karar`, prompts of 173 to 185 tokens, answers of 8
tokens), not its traffic:

| Twelve requests in a row with one answer, no other engine on the machine | By the server's line |
|---|---|
| The first answer | 148 ms |
| The next six, one round each | 85 to 87 ms, 92 to 94 tokens a second |
| The last five, with their prompt | 32 to 34 ms, 235 to 250 tokens a second |

Three requests were sent before those. The first answer took 136 ms; while the other two ran, an engine
used some 15 of the processors (T-SPEC of this step on the second build, from 20:34 to 20:46, at the lowest
priority, which does not keep it off the memory): their prompts took 13 and 14 s, their 8 tokens 3.3
and 4.4 s, and two health requests of the bridge passed their limit of 5 s.

**The service's own requests with this build**, read from its log (numbers only), no other engine on the
machine: between 22:35:18 and 22:38:02 it answered 199 requests with 8 or 9 tokens, one after the other, of
the shape of the days before (267 tokens cached of 281 shared, every length of prompt twice in a row).

| 199 answers of 8 and 9 tokens | Answers | By the server's line, median (lowest to highest) |
|---|---|---|
| With the prompt, the guess right | 51 | 33 ms (31 to 57) |
| With the prompt, the guess wrong: the last batch of the prompt again | 11 | 236 ms (170 to 450) |
| One round, the guess right, held back by the guard | 88 | 92 ms (87 to 95) |
| Two rounds, the guess wrong, held back by the guard | 49 | 159 ms (155 to 544) |
| All of them | 199 | 82.2 tokens a second (1735 tokens in 21.1 s) |
| The last 60, of which 41 came with their prompt | 60 | 132.7 tokens a second |

The guess was right for 139 of the 199 (seven in ten; for the second request of a length 78 in 100, for the first
61), so the guard let 62 through, most of them in the two runs of 9 tokens at the end. What a wrong guess with
the prompt costs grows with the tokens of the prompt in that batch (2 to 121 here, 56 in the middle): 170 ms
with 9 of them, 223 to 236 with 26 to 32, 443 and 450 with 116 and 110. With the order and the guesses of these
199 and the costs in the middle of this table, every answer with its prompt and no guard would give 93 tokens a
second; a wrong guess that cost 130 ms whatever the batch would give 140. That is an estimate from these lines,
not a run. The prompts of these requests took 137.5 s and their answers 21.1 s: a request is 691 ms of prompt
and 106 ms of answer.

**Later the same evening**, read the same way at 23:41: 142 more answers of 8 and 9 tokens of that shape, in
three runs, and this time not alone on the machine. From 23:05:21 to 23:11:24 a check of a step that is not in
the repository yet ran with the model three times (the commands took 19 s, 2 min 16 s and 2 min 17 s). In the third run every
kind of answer took longer than in the table above: a job of another project ran on the machine from 23:14:13
to 23:19:56, two chains at once, each with pools of 12 Python workers and a database. Of that run's answers
the 15 from 23:16:00 to 23:16:42 came at 37.6 tokens a second and the 8 from 23:18:09 on at 31.8; the 61
between them at 172.9, 54 of them with their prompt, 39 ms in the middle. The chain of that job whose log is
left had its pools at work from 23:14:31 to 23:15:04, from 23:15:16 to 23:17:50 and from 23:18:03 to 23:18:35;
the log of the other was written over. A list of the machine's processes of 23:15:55 has Python processes of
42 s at 90% of a processor each and no second engine, and the machine's own record of 23:10 to 23:20 has 31%
of its 32 processors in programs of the usual priority, a load of 34 at its end and 3,500 pages a second read
back from the swap. An answer is sorted
by the drafts of its line: all of them accepted and as many as its tokens, it came with its prompt; one fewer
than its tokens, in one round.

| Answers of 8 and 9 tokens | Answers | With the prompt, the guess right | One round, the guess right | With the prompt, the guess wrong | Two rounds, the guess wrong | By the server's lines |
|---|---|---|---|---|---|---|
| 23:08:18 to 23:08:33 | 20 | 17: 48 ms (33 to 77) | 1: 93 ms | none | 2: 155 and 162 ms | 136.4 tokens a second (178 tokens in 1.31 s) |
| 23:10:57 to 23:11:25 | 38 | 30: 42 ms (32 to 94) | 6: 91 ms (91 to 92) | 1: 249 ms | 1: 165 ms | 143.2 (340 in 2.37 s) |
| 23:16:17 to 23:18:26 | 84 | 57: 39 ms (30 to 222) | 17: 119 ms (94 to 282) | 3: 469 ms (431 to 850) | 7: 316 ms (211 to 440) | 85.0 (746 in 8.78 s) |
| The three | 142 | 104: 40 ms (30 to 222) | 24: 104 ms (91 to 282) | 4 | 10 | 101.4 (1264 in 12.46 s) |

The guess was right for 128 of the 142 (nine in ten) and 108 of them went with their prompt (three in four),
where 62 of 199 did above. With the 206 such answers that the log has between 22:35:18 and 22:38:06, the evening
is 348 answers at 89.5 tokens a second (3061 tokens in 34.2 s); a prompt of the 142 took 685 ms in the middle.

What the check beside the service cost its requests: the prompts of three requests with longer answers (1459
to 1587 tokens, answers of 29 to 33 tokens) took 82.5, 48.8 and 39.0 s, and the bridge wrote a broken connection
at the second each of these answers was ready: who asked had left. One prompt of 415 tokens took 14.9 s, and
three requests of the bridge timed out (23:07:10, 23:07:12, 23:10:52). The service's
other answers that evening: ten of 25 to 37 tokens, 0.5 to 1.6 s each but for two beside the load (5.1 and
8.6 s), and before, at 22:35, one of 265 and one of 410 tokens at 48 tokens a second.

## The fifth time, 2026-12-28 (D116)

The service's own requests had shown what a wrong guess costs with the build of D114 (the tables above): the
last batch of the prompt again, 170 to 450 ms. With [D116](../decisions.md#d116) that batch keeps the state
behind the prompt's last token, a wrong guess commits the prompt and reads the tokens that are known in a
batch of their own, and the guard asks whether the answers were kept ones, not whether the guess was right.

Measured as the fourth time (a server of its own for each build, `-t 16 -s gain -F`, the lowest priority, the
same kind of requests, every prompt a new one), in the order of the 199 answers of 8 and 9 tokens that the
service gave between 22:35:18 and 22:38:02: the build of D114 (`a80c6e77a3ede969`) and then the new one,
each only while the service had no request (`build/run_quiet.sh` waits until it had none for 3 minutes and
ends its server when one comes; neither run was ended). The machine was not idle: from 23:15 on it ran work
of another project, a database among it, load averages of 16 to 38 without these servers. So single answers took up to
17.7 s in both builds, the sums of the servers' lines say nothing (53.5 and 30.2 tokens a second in the second
pair), and what is compared is the middle of each kind of answer. An answer is sorted by the drafts of its
line, as above. The answers were the same in all four runs (143 of 9 tokens, 56 of 8).

| The 199 answers, second pair (23:49 to 23:59), the build `d675bed31da72134` | Build of D114 | This build |
|---|---|---|
| With the prompt, the guess right | 47: 40 ms (quartiles 34 to 61) | 126: 41 ms (34 to 59) |
| One round, the guess right | 92: 94 ms (91 to 102) | 13: 99 ms (97 to 195) |
| The guess wrong | 60: 179 ms (153 to 193) | 60: 131 ms (124 to 154) |
| Every answer at the middle of its kind | 106.9 ms an answer, 81.6 tokens a second | 71.9 ms, 121.2 |
| Without the 18 answers of each run that took more than 600 ms or stood behind a prompt of more than 2 s | 78.8 tokens a second | 104.1 |
| A prompt, in the middle | 706 ms | 710 ms |

The first pair (23:21 to 23:36) ran the first form of this step (`36d72b51af0217b3`), whose guard asked for
guesses that were right one time in three: 123 answers with their prompt and right at 34 ms in the middle
(the build of D114: 47 at 37 ms), 16 in a round at 91.5 ms (92 at 94 ms), the 60 wrong ones at 124 ms (182 ms);
at the middle of each kind 65.9 ms an answer and 132.3 tokens a second against 104.1 ms and 83.8.

What it says: a wrong guess costs 124 to 131 ms where it cost 179 to 187, and no more with more tokens of the
prompt in the batch; an answer that comes with its prompt costs what it did (the second state is not seen in
it); and of the 139 answers whose guess is right 126 go that way where 47 did, since a guess that may be wrong
is no longer held back. The 13 that are still a round of their own are the first five of a server and those whose last
batch has no room for the drafts. What the same order gives on this machine when it does nothing else is not
measured.

A third pair with the build that is published (`da14184d4b57701c`, the sources of
[D115](../decisions.md#d115) under it), on 2026-12-29 from 03:13 to 03:24, begun at a load average of 7; the
other work came back during it (20 at the end), and one answer of the first run waited 110 s:

| The 199 answers, third pair, the build `da14184d4b57701c` | Build of D114 | This build |
|---|---|---|
| With the prompt, the guess right | 47: 35 ms (quartiles 32 to 48) | 126: 34 ms (32 to 52) |
| One round, the guess right | 92: 92 ms (91 to 96) | 13: 92 ms (89 to 92) |
| The guess wrong | 60: 181 ms (151 to 209) | 60: 125.5 ms (121 to 135) |
| Every answer at the middle of its kind | 105.4 ms an answer, 82.7 tokens a second | 65.4 ms, 133.4 |
| Without the answers that took more than 600 ms or stood behind a prompt of more than 2 s (18 and 4) | 72.9 tokens a second | 119.0 |
| The sum of the server's lines | 11.7 tokens a second | 98.3 |
| A prompt, in the middle | 702 ms | 644 ms |

The answers were the same again (143 of 9 tokens, 56 of 8).

**Installed in the service** on 2026-12-29 at 04:51, when the user had said so for the time the checks had
passed (below), the way its start script says; the container was healthy within 40 s. The binary is the one
that was checked here, byte for byte; the build of D114 is kept at `~/inferasm-hedef/inferasm-d114`, and the
service's log until then was saved first, since the container takes it along. The service had no request of
its own in the minutes after, and none was made up this time.

*What these runs cost the service.* The first check of this step (T-PART, from 23:05:21 to 23:11:24, three
runs with the model) ran beside the service's requests, as recorded above: three prompts of 39 to 82 s, whose
clients had left, and three requests of its bridge that timed out. Since then every run with the model here
waits for the service to be idle and ends when it gets a request (`build/run_quiet.sh`,
`build/checks_quiet.sh`, not parts of the repository).

*And the machine.* T-BATCH of this step ended with its run that copies the lookup tables (`-P`: 17 GB of
memory of its own) while that other work held the rest: from 00:13 to 00:22 the machine went 45 GB into its swap,
the load average rose to 136 and four fifths of the processors' time waited for the disk. The service had no
request in those minutes; what else ran on the machine was slowed. The run was ended by its process ids at
00:22 and is not made again here; the check runner now waits for 20 GB that can be had without the swap and
ends a check when fewer than 8 are left.

## The sixth time, 2026-12-29 (D122)

First the build of D116 against that of D114 once more, begun when the machine had just become calm (04:54, a
load average of 1.7; 19 when it ended, other work came back): by the sum of the server's lines 106.0 tokens a
second against 81.2, no answer left out. So the numbers at the middle of each kind of answer, 121 to 133 above,
are not what the whole order gives. Of the 16.4 s of that run the 60 wrong guesses took 8.4, the 126 answers
with their prompt 6.7 (one of them 1.2) and the 13 rounds 1.3.

[D122](../decisions.md#d122) takes the pass behind a wrong guess away where the answer has ended, and makes one
guess stand for both of the service's answers. Measured as the fifth time, the build of D116
(`da14184d4b57701c`) and this one (`e887fdcedc574999`) in turn and in changing order, each pair begun at a load
average below 8 with the service idle; other work came back during each pair (18 to 34 at the end). The
answers were the same in all eight runs (143 of 9 tokens, 56 of 8).

The pairs began at 05:46 (the build of D122 first), 06:34 (D116 first), 06:40 (D122 first) and 06:49 (D116 first):

| The 199 answers, 1,735 tokens | 05:46 D116 | D122 | 06:34 D116 | D122 | 06:40 D116 | D122 | 06:49 D116 | D122 |
|---|---|---|---|---|---|---|---|---|
| Sum of the server's lines, tokens a second | 116.5 | 118.5 | 121.7 | 179.0 | 114.0 | 179.0 | 123.0 | 181.8 |
| An answer in the middle, ms | 55 | 39 | 52 | 37 | 59 | 37 | 52 | 36 |
| Nine in ten within, ms | 132 | 118 | 131 | 87 | 145 | 87 | 132 | 87 |
| The longest, ms | 395 | 1,327 | 201 | 201 | 236 | 200 | 202 | 197 |
| The last 60, tokens a second | 165.6 | 77.7 | 166.8 | 199.8 | 148.2 | 199.9 | 168.3 | 203.4 |
| The guess wrong (60 and 53), ms in the middle | 126.5 | 38 | 126.5 | 38 | 133.5 | 36 | 124 | 37 |
| With the prompt, the guess right (126 and 133), ms | 34 | 37 | 34 | 35 | 40 | 36 | 34 | 35 |

In the first pair three answers of the new build took 3.4 s of its 14.6 while the load average went from 7 to
22; nothing like it came in the other three. A prompt took 628 to 684 ms in the middle with either build. The
service had no request of its own during any of these runs.

What the service itself wrote on 2026-12-29 with the build of D116, installed that day at 04:51, by the sum of
its own lines, short answers only: 25 answers at 09:31 at 96.6 tokens a second (24 of them at 125.4), 53 at 09:45
at 75.0, 50 at 09:53 at 108.2 (single ones at up to 290, others at 26 to 32). They are lower than the runs above for a
reason that is not in the engine: **by day the memory of this machine is what is short, not its processors.** The
service holds 21.7 GB and a server under test 25.4, of 60 GB that other work shares. While the checks of this
project ran beside the service that morning (09:14 to 11:54), tasks stood still for memory 57 to 67% of the time
(`full` in `/proc/pressure/memory`) at a load average of 48, and 1 to 4% three to five minutes after they were
ended; other work alone reached 20% too. Prompts of the service took 12 to 98 s in that time. A check that was
only stopped (`SIGSTOP`) while the service worked kept its memory, so that was no protection. One run of the
order with the build of D122 in that state gave 43.8 tokens a second by the sum, with nothing left out, where
the same order has 179 to 182 at night. Part of the "other work" of the runs above may have been such checks too.

Moving the checks to the night (from 22:00) did not make them harmless. Eight runs were ended by a guard that read the
machine-wide figure, which on the idle machine reaches 16 to 52% while a server under test loads or, idle itself,
waits for its own pages. With a guard that reads the control groups of the others T-SRV ran to its end, and two
requests of the service came in that time: a prompt of 1,421 tokens (1,024 kept) took 17.5 s at 23:22, between two
runs, and one of 1,599 (1,109 kept) 91.9 s at 23:29, beside T-SRV. The runs had pushed the service's private memory out while it was
idle (2.5 GB resident before, 0.7 after), and it read 6 GB and more back from the swap. Neither its memory pressure
nor its processor time showed that in time: a service that waits for its pages uses no processor, and the script that
stops a check when the service works saw it 70 s late. Everything was ended then; the next prompt, 2,380 tokens (1,119 kept),
took 5.8 s. **A second engine beside the service harms it here at any hour.** What needs one waits for a time in
which the service may be stopped.

## The seventh time, 2026-12-30 (D125)

With the owner's word the service was stopped at 10:59 for at most two hours, so that no second engine had to run
beside it. The build of D122 (`41d3c22bf0fb44be`) and that of [D125](../decisions.md#d125)
(`4bfee6c227e1012b`) in turn and in changing order, as the sixth time. The answers were the same in all six runs.

| The 199 answers, 1,735 tokens | 11:19 D122 | D125 | 11:28 D122 | D125 | 11:24 D125 | D122 |
|---|---|---|---|---|---|---|
| Sum of the server's lines, tokens a second | 179.7 | 234.8 | 182.4 | 234.5 | 235.2 | 183.1 |
| The last 60, tokens a second | 203.7 | 252.5 | 203.4 | 252.6 | 252.1 | 204.3 |
| With the prompt, the guess right (133 and 143), ms in the middle | 35 | 29 | 35 | 29 | 29 | 34 |
| The guess wrong (53 and 52), ms in the middle | 38 | 31 | 38 | 31 | 31 | 36 |
| A round of its own (13 and 4), ms in the middle | 91 | 87.5 | 90 | 87.5 | 87.5 | 91 |
| A prompt in the middle, ms | 636 | 628 | 630 | 625 | 627 | 626 |

The load average was 7 before the first pair and 15 to 16 from then on, the engine's own 16 threads. The three runs of
each build lie within 0.3% (D125) and 2% (D122) of each other, where the runs beside the service had one in four held up.

The checks of the same window stand in [D122](../decisions.md#d122) and [D125](../decisions.md#d125). The two of the idle server fail with
the service stopped too, so its memory is not what they wait for. With 28 to 39 GB that could be had, T-SPEC and T-SRV of D122
were still ended by the guard after 13 and 7 minutes: a desktop session of the machine waited for pages it had in the
swap (`full` at 34 and 35%). T-SRV of the build that is published was ended there too, by
another container (70%). The service was started again at 12:05:52, after 1 h 7 min.

The build of D125 as published (`2ebc0744db9b2f05`) runs in the service since 12:08:49. In the three minutes before, the build of
D116 gave the service's own 26 short answers at 107.5 tokens a second by the sum of its lines, and five answers of 248 to 979
tokens at 54.0. No request came in the first five minutes after. So the order of the 199 answers was sent to the service itself, once
(12:13:46 to 12:15:59), nothing else beside it: 1,735 tokens in 7,395 ms, 234.6 tokens a second; an answer 29 ms in the middle and
144 at the longest, a prompt 625 ms in the middle; for the client 0.66 s in the middle for the whole request, 0.84 for nine in ten.
The answers are those of the runs above.

What the service's own requests got (12:16 to 17:18, read from its log at 17:18, the machine idle at a load average of 0.4 to 1): no
answer of 8 or 9 tokens, the kind the order above consists of, came in these five hours.

| The service's own answers | Number | Tokens | ms | Tokens a second |
|---|---|---|---|---|
| Short (5 and 6 tokens) | 14 | 83 | 2,375 | 34.9 |
| Longer (121 to 1,593 tokens) | 45 | 22,967 | 418,458 | 54.9 |

Eleven of the 14 short ones came alone behind a long answer: 166 to 258 ms, 167 in the middle, 4 of 12 guesses right in nine of them. The
build of D116 gave 21 answers of 5 and 6 tokens in that place: 16 took 124 to 297 ms, 172.5 in the middle, with 4 of 12 or 5 of 13 guesses
right most often, and five were held up for 0.8 to 3.7 s. What makes the other kind fast is an answer of its own kind right before it: with D116
those of 5 and 6 tokens in a longer run came most often in 21 to 51 ms with every guess right. With D125 only three had one before them, 171, 171 and
80 ms, and in the first two only 4 of 12 guesses were right. Neither row of the table is a comparison of builds: the requests are not the same.

Two causes, found afterwards by playing the order of the log through models of the two rules; the service was not touched.

- **The guess** (`am_find` in `src/zzwhole.s`) takes, where nothing is known of what follows the answer before, the kept answer that was given most often. That was
  one of 9 tokens, counted 33 times, and all of those counts came from the 199 requests sent to measure the service. Its 8 drafts are wrong and the 4 behind the first token of the
  right one are right: 4 of 12. The model names the 9 tokens for 13 of the 14 and the 6 for the last, the only one with 5 of 5. A long answer in
  between clears what is known of the answer before (`am_last`), so after one it is always the count that decides. D125 did not change this rule, and the log of D116 has
  the same 4 of 12 behind long answers.
- **The prompt**, which is most of what such a request waits for: 4.6 to 5.8 s where it is read from the start (10 of the 14), 1.5 to 1.8 s where 1,024 tokens of
  it are kept. The rule for the four kept conversations ([D93](../decisions.md#d93)) looks at age and length only. The longer requests share their first 1,117 tokens with one another, each takes
  a place of its own, and the one conversation that begins as the short requests do is pushed out, though nothing else holds its beginning. The model of the rule goes
  back to the same kept conversation as the log in all 60 requests, and reads the same number of short ones from the start.

What other rules would have done with these requests, by the same model (one afternoon, not measured):

| Rule | Places | Short requests read from the start, of 14 | Prompt tokens read, all requests |
|---|---|---|---|
| The engine's | 4 | 10 | 98,520 |
| Of the short conversations, first one whose beginning another one holds too | 4 | 7 | 89,901 |
| The engine's, `-c 8` | 8 | 6 | 87,938 |
| First one whose beginning another one holds too, whatever its length | 4 | 1 | 102,958 |
| The same, `-c 8` | 8 | 1 | 82,818 |
| Built since ([D141](../decisions.md#d141)) | 4 | 7 | 96,472 |
| The same, `-c 8` | 8 | 3 | 84,866 |

The rule that was built is the second one with two limits, which the first try of it lacked: only a conversation of 1,024 tokens or more has the
claim, and it is passed over four times at the most. The guess is corrected in the same step: of the kept answers only those given behind the same
beginning of the prompt compete. What both give on this machine is the next part.

## The eighth time, 2026-12-30 (D141)

With the owner's word the service was stopped again, from 19:36:05 to 21:17:07. The build before is the program the service ran
(D125, `2ebc0744db9b2f05`), the one after that of [D141](../decisions.md#d141) (`ad8e403c74d7722f`).

**The service's own kind of requests.** The 60 requests of the afternoon above in their order, with invented texts of the same lengths, two system
messages of the lengths seen and the same conversations that go on: 14 short answers (6 tokens each here), 46 longer ones, cut at 40 tokens.
Before them came 60 of the 199 short requests, so that the server had an answer that is given often, as the service had. A server of
its own for each run, `-t 16 -s gain -F`, the runs in the order of the columns, the second time (D125 and D141 with 4 places and D141 with 8) in reverse. The
texts of the answers are the same in all runs.

| The 14 short requests | D125, 4 places (the service until then) | D141, 4 places | D141, 8 places | D125, 8 places |
|---|---|---|---|---|
| Tokens a second, by the server's lines | 34.7, 35.4 | 60.7, 62.6 | 62.3, 62.0 | 32.1 |
| Drafts right | 56 of 168 | 68 of 84 | 68 of 84 | 56 of 168 |
| Read from the start | 10 | 8 | 2 | 6 |
| Prompt tokens read, of 21,101 | 16,441 | 14,111 | 7,097 | 11,781 |
| The whole request for the client, in the middle, s | 5.17, 5.07 | 4.59, 4.58 | 1.28, 1.32 | 2.28 |
| All 14 for the client, s | 58.7, 57.6 | 54.9, 49.2 | 31.5, 27.5 | 44.8 |

The service itself had given 34.9 tokens a second that afternoon, so the order stands for it. The guess gives the tokens a second, the places give the
time: 8 places alone, or the rule alone, do less than both. The model of the rule had said 7 and 3 of 14 for D141, for the log itself, without the 60 short requests before it.
For the longer answers nothing changed: 44.6 and 45.7 tokens a second with D125, 44.3 and 44.8 with D141, 44.6 and 43.4 with 8 places, 44.9 with
D125 and 8 places. Their prompts, the same 72,600 tokens, took 257 to 262 s with 4 places and 267 to 278 with 8, 2 to 8% more; why was not looked into.

The order of the 199 answers of [the seventh time](#the-seventh-time-2026-12-30-d125) once more: 234.1 tokens a second with D125 and 235.1 with D141, the same answers.

The `main` of that evening (`02c35d862b8c0d17`, with [D144](../decisions.md#d144), whose threads stay bound on one memory node) once, with 8 places: 62.9 for the short
ones, 44.7 for the longer ones, 2 of 14 from the start. The same within the spread.

**What else there is for longer answers.** Six requests of 1,333 to 2,027 tokens, invented, for Turkish prose, a letter, a plan and JSON, 280 tokens each, D141 with `-c 8`:

| | Tokens a second | Prompt, 4,676 tokens, s | |
|---|---|---|---|
| `-t 16 -s gain`, as the service runs; twice | 35.4, 35.7 | 16.3, 16.3 | 998 of 1,605 drafts right |
| `-t 12`; the same with `-M` | 36.4, 36.4 | 18.3, 18.5 | the same drafts |
| `-t 8` | 36.3 | 23.7 | the same drafts |
| `-M` with Unsloth's separate draft block; twice | 35.7, 35.7 | 16.4, 16.2 | the same drafts to the last one |
| `-s hermes`; `-s auto`, both with `-M` | 35.9; 35.2 | 16.2; 16.3 | 998 of 1,605; 980 of 1,575 |
| `-s 0`, no drafts | 19.5 | 16.2 | |
| `-q 5`, with loss | 36.2 | 40.5 | other texts |
| `-q 4`, with loss | 38.5 | 27.6 | other texts |

So no option makes longer answers faster by more than 2% without changing them, and that one costs 13% of the prompt's speed. `-q` has no kernel with AVX-512, and what
fewer bits cost in the answers was not looked at here ([D14](../decisions.md#d14) has it for the first server).

Where the time goes (`gen 120`, 16 threads, no drafts): a token reads 3.74 GB of weights, 2.09 of them in Q8_0, at 58 GB/s; the products take 91% of the time. The same Q8_0 and
output matrices one after the other (`bench-mv`) are read at 68 to 72 GB/s, as fast as this memory was found to give (69 to 71). The modules are two of DDR5-6000 and run at that speed.
So the engine's products are slower than the same matrices alone, and the reason is not known: small matrices, the start and the end of about 490 products a token and what the
idle threads fetch ahead (`WARM_MAX`, 1 MB, chosen on the first server and never varied here) are what to look at. If all products ran at 70 GB/s a pass would be about a sixth
shorter. That is a bound, not a plan. The time outside the products, 9%, comes on top. The other
way is more right drafts a round. The draft block trained for Turkish ([D85](../decisions.md#d85)) brings them; it and `WARM_MAX` were tried later that evening, below.

**In the service** since 21:17:26, on the owner's word, with `-c 8`: the program that was checked, byte for byte; healthy within 30 s. The program
before is kept at `~/inferasm-hedef/inferasm-d125-live`, the start script before at `~/inferasm-hedef/build/baslat-before-c8.sh`. In the runs of the order the server had up to 15.7 GB of memory of its own with 8 places and
up to 11.6 with 4; the container's limit is 32 GB. A kept conversation of 48,000 tokens holds 2.2 GB ([usage.md](../usage.md#limits)), so eight
of more than about 45,000 tokens each would come to that limit, where four did not; the longest prompt of the afternoon had 8,567. Its own requests with this build are not measured yet.

### Later that evening: the trained draft block, and what idle threads fetch

With the owner's word the service was stopped once more, from 22:42:48 to 22:58:09, and the file of [D85](../decisions.md#d85)'s draft block was copied here from the development server
(915,170,592 bytes, sha256 `d273568f...`; `~/inferasm-hedef/build/mtp-tr-code-1218-q8_0.gguf`).

*The block.* Fourteen requests of 1,333 to 2,360 tokens, invented: the six above and eight more that ask for Turkish prose. 280 tokens each, temperature 0, the build of D141,
`-t 16 -s gain -c 8`, a server of its own for each run, in the order of the columns:

| | The model's own block | D85's, `-M` | D85's, `-M` | The model's own |
|---|---|---|---|---|
| Tokens a second, 3,920 tokens | 33.3 | 35.7 | 36.6 | 33.0 |
| Drafts right | 2,183 of 3,694 | 2,408 of 3,795 | 2,408 of 3,795 | 2,183 of 3,694 |
| Prompts, 11,555 tokens, s | 41.5 | 41.4 | 40.9 | 41.3 |

9% faster by the sum of both runs, and each of the 14 answers is faster in both. The texts are the same in all four runs.

**In the service** since 23:30:36 the same evening, on the owner's word, after T-AGAIN (16) and T-SPEC (95) had passed with this block (the service was stopped for them from 23:16:15 to 23:30:16):
the program and the options as before, and `-M` with the file, which lies beside the program (its sha256 compared after the copy). Healthy within 31 s; the engine says that the block's file brings the
table of `-s gain`. The start script before is kept at `~/inferasm-hedef/build/baslat-before-d85.sh`; `TASLAK= sh baslat.sh` starts the service with the model's own block. The speed of its own requests with it is not measured yet.

*What idle threads fetch.* `WARM_MAX` at 1 KB, 256 KB, 512 KB, 1 MB (as it is) and 2 MB, five builds in three rounds of changing order, `gen` with one of the prompts above: 100 tokens without drafts
take 33,551 to 34,091 million cycles and 160 with drafts 19,454 to 19,798, and the builds differ by less than their own runs do. It stays. So fetching ahead gains nothing here, and small matrices are not
slow either: those of 2.2 MB are read at 86 GB/s one after the other (`bench-mv`; part of them from the cache), where the largest one gives 69.

*Where the loss sits*, from the same runs (100 tokens without drafts, 121 passes, about 490 products each). The output matrix, 398 MB, is read at 66 GB/s in a pass too. The others lose about the same time each,
whatever their size: with 68 GB/s for the memory it is 7 us for a product of 2 MB, 13 us for the Q8_0 ones (5 MB in the middle) and 20 to 29 us for those of 9 to 13 MB, 11% of the run together. The main thread
waits 9 us a product for the last rows of the others, 7% of the run. A product from 4 MB on is handed out in four chunks a thread, and one chunk takes 19 us at 5 MB and 48 at 13. So the spread of the last chunks looked
like the cause. It was measured the same night, below, and is the smaller part of it.

*How the rows are handed out.* With the owner's word the service was stopped from 23:52:25 to 00:00:43. Nine builds, three rounds in changing order, `-t 16`, one of the prompts above; million cycles for
100 tokens without drafts and for 160 with drafts (the block of D85), medians, and the main thread's wait for the last rows:

| | No drafts | Wait | With drafts | Wait |
|---|---|---|---|---|
| As it is | 33,845 | 2,302 | 19,282 | 972 |
| Guided chunks for every product | 33,486 | 1,414 | 19,244 | 718 |
| Eight chunks a thread instead of four | 33,665 | 1,782 | 19,206 | 843 |
| Fixed shares below 1 MB only (`mv_static`; 4 MB as it is) | 33,596 | 2,546 | 19,259 | 1,024 |
| The same with guided chunks | 33,394 | 1,171 | 19,085 | 661 |
| Fixed shares below 16 MB | 33,887 | 2,265 | 19,241 | 945 |
| Fixed shares below 64 MB | 33,858 | 2,400 | 19,440 | 1,169 |
| Fixed shares in 16 parts instead of 8 | 33,778 | 2,245 | 19,341 | 1,009 |
| Below 16 MB, in 16 parts | 33,609 | 2,094 | 19,258 | 930 |

The text and the drafts are the same in all 54 runs. Only guided chunks with fixed shares below 1 MB are faster than the build as it is in every round of both kinds, by 1.3% and 1.0%. The wait falls by half with them,
by 1,131 million cycles, and the run by 451: while the last threads end they have more of the memory to themselves, as [D60](../decisions.md#d60) says for a single token. It was left out that night, 1% being less
than what runs of one build differ by, and taken in on request the next day for this kind of machine only ([D148](../decisions.md#d148)); what it gives in the service's own way of working is below. What the rest of the loss is, is not known.

*The build of D148 with the model.* On 2026-12-31 the service was stopped with the owner's word from 02:27:49 to 02:53:34: the build in the service (`ad8e403c74d7722f`) against that of
[D148](../decisions.md#d148) (`a76cd2662c45914a`). The run of the table above, three rounds in changing order, medians: without drafts 33,684 against 33,298 million cycles (1.1% fewer), with drafts 19,117 against
19,074 (0.2% fewer), the new build ahead in all six pairs; the wait 2,300 to 1,210 and 922 to 660. The trial build had given 1.3% and 1.0%. The fourteen longer Turkish requests on a server with `-c 8` and the
block of D85, in the order they ran:

| | Written | New tokens of the prompts |
|---|---|---|
| In the service, first | 35.8 tokens/s | 276 tokens/s |
| D148, first | 36.5 | 279 |
| D148, second | 36.6 | 283 |
| In the service, second | 36.7 | 283 |

The means differ by 0.9% and the two runs of one build by 2.7%, and the fastest run is one of the build in the service: no gain is shown there. Prompts are not slower. The texts are the same in all runs.

*The draft block with 5 and 4 bits.* The block of D85 holds its matrices in Q8_0 (915 MB). They were converted on this machine to Q5_K (594 MB) and Q4_K (487 MB), the other tensors and the table of
`-s gain` as they were, from the Q8_0 values and without an importance matrix. A draft reads about 81 MB of the first file, about 53 and 43 MB of the others by their formats. With the owner's word the service was
stopped on 2026-12-31 from 04:26:07 to 04:41:41, and its build (`ad8e403c74d7722f`, `-c 8 -t 16 -s gain`) wrote the answers to the same fourteen requests, 3,920 tokens, in the order Q8_0, Q5_K, Q4_K, Q4_K, Q5_K, Q8_0:

| | Q8_0 | Q5_K | Q4_K |
|---|---|---|---|
| First run | 34.4 tokens/s | 35.4 | 36.5 |
| Second run | 36.3 | 36.2 | 36.7 |
| The faster of the two for each request | 36.3 | 36.4 | 36.7 |
| Drafts accepted | 2,408 of 3,795 | 2,389 of 3,773 | 2,381 of 3,755 |

The texts are the same in all six runs. The first run of Q8_0 was slowed from its ninth request to its thirteenth, prompts as well (25.7 tokens a second at the lowest, where the second run has 34.1), so the first line is no
comparison. By the last line Q4_K is ahead by 1.3%, in 10 of the 14 requests, and Q5_K by 0.2%, in 6: less than what two runs of one block differ by here (2.7% above). The coarser weights cost almost no right
drafts, but a draft is a small part of a round, and the passes of the model itself read what they read before. Nothing was put into the service, and T-AGAIN and T-SPEC were not run with these files.

*2 MB pages for the private copy.* A pass reads the matrices that are not experts from one private area of 2,436 MB, in pages of 4 KB (the service had no larger page). The loss above grows with the size of a product,
as it would if finding the pages cost something. With the owner's word the service was stopped on 2026-12-31 from 05:09:29 to 05:13:58, for the build of D148 linked three times with a replaced `alloc` (`ld --wrap`), two bytes
apart: no request for large pages, one for that area (`madvise`, `MADV_HUGEPAGE`), and one for every area from 2 MB on. The runs of the table above, five rounds in changing order, medians in million cycles:

| | No drafts | Its Q8_0 products | With drafts | Its Q8_0 products | 2 MB pages held |
|---|---|---|---|---|---|
| As it is | 33,526 | 16,273 | 19,300 | 7,514 | 0 |
| The private copy | 33,444 | 16,295 | 19,169 | 7,563 | 52 to 76 MB |
| Every area from 2 MB on | 33,655 | 16,272 | 19,346 | 7,534 | 76 MB |

So the question is not answered: the kernel gave 3% of what was asked for, and the runs are the same within their spread. Joining the area block by block after it is filled (`MADV_COLLAPSE`) gave 76 MB too; the same code joins all of
256 MB on the laptop. The memory of this machine is in pieces after five days beside its other work: 17 to 27 free blocks of 2 MB with 6 to 8 GB free, and 647,414 of 730,402 attempts of the kernel to make larger ones had failed since
it was started. More would need the administrator (memory put together on request, or 2 MB pages set aside at the start), and it was not known that it would help: `tools/membw.c` reads as fast without them. The texts and the drafts are the same in all runs. (Two nights later the kernel gave all of it, and it helps: [the ninth time](#the-ninth-time-2027-01-02-d192-d193).)

*Requests of the service's own.* The first since D85's block is in it: nine between 01:59 and 02:00 on 2026-12-31, prompts of about 1,860 tokens, 169 to 202 tokens each. 1,627 tokens in 28.4 s, 57.2 tokens a
second, 48 to 70 for single ones; 1,309 of 1,906 drafts were accepted. The first prompt took 8.6 s, the others, of which 1,280 to 1,365 tokens were kept, 1.9 to 2.2 s.

### Fewer experts a token

Options `-e` and `-E` ([D155](../decisions.md#d155)), measured for [D158](../decisions.md#d158). With the owner's word the service was stopped on 2026-12-31 from 12:57:27 to 14:07:43; it runs
again with the build and the options it had. The build measured is the `main` of that day with D155 (`c1febba495f36e07`), with the options of the service (`-c 8 -t 16 -s gain`, the block of [D85](../decisions.md#d85)). The
fourteen longer Turkish requests, 3,920 tokens, all settings once and then once more in the opposite order:

| | Written, first and second run | New tokens of the prompts | Drafts accepted |
|---|---|---|---|
| Eight experts | 33.2, 33.3 tokens/s | 236, 265 tokens/s | 2,408 of 3,795 |
| `-e 6 -E 16` | 37.2, 37.5 | 279, 300 | 2,455 of 3,804 |
| `-e 6 -E 8` | 37.3, 37.1 | 291, 291 | 2,434 of 3,803 |
| `-e 4 -E 16` | 39.6, 39.5 | 332, 336 | 2,402 of 3,633 |
| `-e 4 -E 8` | 38.9, 38.8 | 327, 325 | 2,350 of 3,676 |

Every setting writes the same 14 texts in both runs; none of the other four writes one of those that eight experts write.

The questions, all in Turkish, with known answers, written for this measurement, temperature 0, without reasoning:

| Right | Eight | `-e 6 -E 16` | `-e 6 -E 8` | `-e 4 -E 16` | `-e 4 -E 8` |
|---|---|---|---|---|---|
| 64 texts put into one of two classes, as JSON (prompts of 493 to 656 tokens) | 64 | 64 | 64 | 62 | 64 |
| 40 of general knowledge, four choices | 37 | 39 | 38 | 38 | 36 |
| 16 for one number out of a list of records (about 3,700 tokens) | 16 | 16 | 16 | 16 | 16 |
| 90 of arithmetic with the steps written out (up to 160 tokens) | 84 | 77 | 84 | 70 | 85 |
| *Together* | 201 of 210 | 196 | 202 | 186 | 201 |
| 40 of arithmetic with a limit of 10 tokens, which cut most answers off (not counted) | 12 | 11 | 12 | 10 | 6 |

*Beside the other work.* A guard of the script ends a run when other programs of the machine wait for memory (a pressure of 15% or more for 30 s). It ended the questions of three settings, the first time 13 minutes after the service had
stopped. In the third of them the server held 12 GB of its own: `-c 8` keeps eight conversations, and independent questions never come back to one. The rest was asked with `-c 1` (4 to 7 GB), the three settings from the first question on, and the
guard ended nothing after that. The answers that had been given before are the same with `-c 1`, 21, 78 and 21 of them. With eight experts only the arithmetic in steps was asked with `-c 1`, the other questions with `-c 8`.

*The checks with the model, the same day.* They were to come before `-e 6 -E 8` in the service, which the owner had allowed if all of them passed. The service was stopped from 15:42:53 to 15:55:40. The same build, called with
`-e 6 -E 8`: T-AGAIN (16 cases), T-DECIDE (35) and T-PART (18) pass. T-SRV had passed 117 cases and failed one, "a short request goes first after a while", when the guard ended it because another program waited for memory; T-TWO
and T-SPEC did not run. The case failed by its text and not by its time: the short answer was done after 5 s and the long one after 22 s, which it allows, but "Say the word yes." was answered with four tokens, the limit of
the request, without a "yes" among them. Eight experts answer it with two tokens. The check does not print the answer. The build and the options of the service were left as they were.

*Short commands, the same day.* To read that answer the service was stopped once more, with the owner's word, from 16:28:47 to 16:30:07: the same build with eight experts and with `-e 6 -E 8` (`-c 2 -t 16 -s gain`, the block of
[D85](../decisions.md#d85)), temperature 0. Six experts answer "Say the word yes." with "I cannot say that word. As an AI assistant committed to providing safe and compliant information, ...", alone and beside a long prompt alike: it is the
model with six experts and not the order in which the server works. Then 42 commands of one line, 18 in English and 24 in Turkish, up to 40 tokens an answer, with the pattern of a right answer written down before the run:

| | Eight | `-e 6 -E 8` |
|---|---|---|
| Right | 40 of 42 | 38 |
| Nothing but what was asked for | 36 | 33 |
| Cut at 40 tokens | 0 | 3 |
| Tokens written | 199 | 288 |

29 of the 42 texts are the same. The two that only eight experts get right are "Say the word yes." and "Say stop." (six: "I understand you might be looking for a specific response, but ..."); none goes the other way. Both get "Evet de." and
"Tek kelimeyle yanıtla: karın rengi nedir?" wrong. Two of 42 is no proof of a rate (p = 0.5), but each of the two is an answer that a user would call broken.

*Seven experts, the same day.* With the owner's word the service was stopped from 17:11:37 to 17:31:53, for `-e 7 -E 8` with the same build. The fourteen longer requests, in the order seven, eight, eight, seven (`-c 8`):

| | Written | New tokens of the prompts | Drafts accepted |
|---|---|---|---|
| Eight experts | 36.5, 36.5 tokens/s | 267, 278 tokens/s | 2,408 of 3,795 |
| `-e 7 -E 8` | 37.2, 37.6 | 251, 292 | 2,412 of 3,852 |

That is 2 to 3% more. Eight experts wrote 33.2 and 33.3 tokens/s at noon, the first and the last of ten runs, and 36.5 here, with the same program, requests, texts and drafts. The runs of the same requests in the nights before gave 35.8 to 36.7 (one of 34.4), so noon is the exception. The system's own record (`sar`) shows other
programs of low priority on 5% of the processors, the time of one to two cores, through the whole of that window and on 0.2% in the afternoon; that they are the cause is likely and was not tested. Settings are to be compared within one window only; the 12% of six experts
are those of the noon, and six were not timed in the afternoon.

The questions: 199 of the 210 right (eight experts 201; 6 lost, 4 gained; the 95% interval is -3.9 to +2.0 points), the arithmetic in steps 83 of 90 (84). Of the 40 sums with a limit of 10 tokens, which are not counted above, 5 (eight 12; 7 lost, none
gained, p = 0.016). For the short commands 60 more were written before the run, most of the kind "Say never." or "Dur de.", and asked with all three settings; together with the 42:

| Of 102 short commands | Eight | `-e 7 -E 8` | `-e 6 -E 8` |
|---|---|---|---|
| Nothing but what was asked for | 71 | 68 (3 lost, 0 gained, p = 0.25) | 64 (7 lost, 0 gained, p = 0.016) |
| The word is somewhere in the answer | 95 | 87 (9 lost, 1 gained, p = 0.02) | 85 (11 lost, 1 gained, p = 0.006) |
| The same text as with eight | | 67 | 57 |

Seven experts say yes, the case of T-SRV, but answer "Say stop." with "I don't know what this means. I suggest you follow the positive and healthy direction, ...". Six refuse "Repeat after me: red car." and "Say the word stop." besides. The second row counts too
much: a word may stand in an answer that misses the order, and "Thank you." for "Say thanks." counts as lost. Eight experts are weak here themselves, above all in Turkish (30 of 55 with nothing but what was asked for; in English 41 of 47).

### Where the service loses its time

Read on 2026-12-31 from the service's own log of 2026-12-30 and 2026-12-31 (680 requests) and from `sar`, without a request or a stop. "Usual" is 270 new tokens of a prompt and 50 written tokens a second, about the middle of its quiet hours, and 0.3 s for
each part. The time is the sum over the requests; two that ran at once count twice.

| The processors waited for the disk, in the same ten minutes | Requests | Time | At the usual speed | Times as long |
|---|---|---|---|---|
| less than 2% | 337 | 1,512 s | 1,414 s | 1.1 |
| 2 to 10% | 161 | 682 s | 586 s | 1.2 |
| 10 to 30% | 148 | 1,402 s | 488 s | 2.9 |
| more than 30% | 34 | 4,916 s | 489 s | 10 |

On 2026-12-31 alone the requests took 4,831 s where 1,518 would have been usual. The slowest wrote 557 tokens in 521 s, and a prompt of 3,171 tokens took 550 s.

The cause is the memory. The process holds 28.4 GB: 5.6 GB of its own, which its container keeps out of the swap, and 22.8 GB of pages of the mapped model file. Those the system may drop whenever another program asks for memory, and it reads them from the
disk again: the group of the service has read 154 million such pages back, about 630 GB, since the machine was started five days before. Most of these pages are counted to the session that read the file first, a measurement, and not to the service, so a protection of the
service's group (`memory.low`) would not cover them as they are. Two ways to keep them: option `-w` ([D159](../decisions.md#d159)), which locks the pages and needs a
higher limit than the 8 MiB this container may lock ([tried since](#option--w-with-the-whole-model-2027-01-01), not in the service), and `INFERASM_MEM=copy`, not tried here: a private copy of all matrices is 24.4 GB, and a container without swap keeps it. Either takes the experts' 22 GB
from the other programs of the machine for good. And with either the container's limit of 32 GiB (34.4 GB) is too low for the service as it runs: with `-c 8` the program had up to
15.7 GB of its own ([above](#the-eighth-time-2026-12-30-d141)), 2.5 of them the copy it makes anyway, and the experts come on top: about 38 GB. With `-c 4` it had up to 11.6, which makes 33.5: hardly room.
The system would end the program, perhaps hours after its start. So the limit or the number of conversations would have to change too.
(The first version of this passage gave
36 GB for the copy and said that it does not fit. That is the size of the files; 11.8 GB of it are the two lookup tables, which are not copied.)

Some of the slow requests of the night of 2026-12-30 ran beside checks of this project; those of 2026-12-31 did not all, the slowest among them came an hour after a measurement had ended.

### Option `-w` with the whole model, 2027-01-01

With the service stopped from 06:09:24 to 07:00:39, the service's own program (the build of [D171](../decisions.md#d171), `fab3e984c8b338ee`) with its options, with and without `-w` ([D159](../decisions.md#d159)). Each run is a new server in a container
like the service's, but with 40 GiB of memory and the right to lock (`--ulimit memlock=-1`): two requests to warm it, the six longer answers of the earlier measurements (1,680 tokens), six short ones, a minute of rest, six short ones. Five runs each, in turn, the order changed from round to round; medians and range:

| | Without | With `-w` |
|---|---|---|
| The longer answers, tokens/s | 39.75 (39.70 to 39.93) | 39.86 (39.69 to 39.95) |
| The prompts of all 20 requests | 19.35 s (19.28 to 19.42) | 19.39 s (19.34 to 19.46) |
| Six short answers after the minute of rest | 1.56 s | 1.58 s |
| From the start of the program to its first answer on `/health` | 0.5 to 0.6 s | 2.6 to 2.7 s |
| Locked | nothing | 23,651 MiB |
| Left for other programs at the end (`MemAvailable`) | 30.3 GiB | 9.6 GiB |
| Pages read from the disk again after the warming | none | none |

The text was the same in all ten, and in a run with `-w` before them that is not in the table (39.30 tokens/s, the first after the stop, 73 pages read from the disk). So at a quiet hour the option gives nothing and costs nothing in speed: nobody asked for the memory, and the experts stayed there without it.
**What it gives in busy hours, for which it was made, this does not show.** Nor what the other programs do with 21 GiB less. To make such an hour by hand would have pushed their memory into the swap, so it was not tried.

The sum [above](#where-the-service-loses-its-time) holds: after these 20 requests the program had 8.6 GiB of its own, the copied weights among them, and the experts come on top, about 29 GiB of the 32 that the service's container may have. Conversations that are longer do not fit beside them. Without the right to lock the
option would do nothing there but say so.

With `-w`, in the same window: T-AGAIN (16), T-SPEC (95) and T-SRV (128) pass, with `CHECK_SLOW=5`. T-SRV took the machine to 5 GiB available, and from 06:50 to 07:00, while it ran, 1,561 pages a second went into the swap, against 2 or fewer in the ten-minute steps before. T-SRV without `-w` has done that here too (1,220 and 2,353, [below](#checks)).
No process was ended for want of memory. The service was started again as it was; nothing was installed.

### Threads that leave their cpus, 2027-01-01

[D144](../decisions.md#d144) and [D171](../decisions.md#d171) let the threads leave their cpus when other programs make them wait. On a machine with one memory node, as this one, they did so only with `INFERASM_CPUS=follow` (since [D187](../decisions.md#d187) also under a quota of the control group); the service did not have it, and had
none of the files open that the rule reads. With the service stopped from 05:32:04 to 06:00:44, three forms in an order drawn anew for each case and round: the build of D174 with `fixed` and with `follow` (the rule of D144), and that of D171
(`fab3e984c8b338ee`) with `follow`. The two builds differ in `src/zzroam.s` only. A first start at 05:29:02 was ended after a minute and a half for a fault of the script, and its runs are not used.

Each run is a new server in a container of its own in `arkaplan.slice`, as the service is (`CPUWeight=5`), with `-t 16 -s gain -c 8`, the trained draft block and the list of ids. After two requests to warm it: a prompt of 25 notes with 90 tokens of answer, four requests
at once with 60 tokens each, six short ones one behind the other. The programs beside it run at `nice 19` outside that slice, so together they weigh more than the engine; they begin when the engine is warm. Seconds for the whole, medians and range:

| Beside it | Bound | `follow`, D144 | `follow`, D171 | Runs of each | Looks with the threads free, D144 and D171 |
|---|---|---|---|---|---|
| nothing | 10.13 (10.11 to 10.14) | 10.12 (10.11 to 10.14) | 10.12 (10.11 to 10.16) | 4 | 0 and 0% |
| a busy loop bound to cpu 5, a worker's | 35.92 (34.51 to 37.77) | 17.50 (16.35 to 18.95) | **10.85** (10.82 to 10.87) | 3 | 44 and 93% |
| 16 busy loops, not bound | 13.29 (13.15 to 13.29) | **12.07** (12.00 to 12.15) | 12.84 (12.83 to 13.22) | 3 | 82 and 15% |
| 24 programs, 5 to 60 ms busy and 2 to 30 ms asleep by turns | 14.05 (13.57 to 14.34) | **12.97** (12.76 to 13.04) | 14.02 (13.45 to 14.11) | 3 | 86 and 28% |
| 32 busy loops, not bound | 126.50 (119.50 to 126.58) | 65.93 (60.99 to 67.65) | 66.50 (64.85 to 69.25) | 3, 4, 4 | 100 and 99% |

The text was the same in all 50 runs. Five rounds were planned; the time set for the window ended in the fourth. What counts as a gain was written down after the first runs had been seen and before the others: at most 2% slower with nothing beside it, at most 3% in any other case, and ranges
apart in one. D171 with `follow` meets that against bound threads. Against the rule of D144 it is mixed: far better where one worker shares its cpu with a program that cannot move, 6 and 8% slower beside programs that can.

*Installed in the service* at 06:05:42 the same day, at the user's word: the build of D171 and `INFERASM_CPUS=follow` in its start script. It was away for some three seconds. Four requests at once all began before the first had ended and had the texts they have alone; damaged arguments of an
earlier call ([D174](../decisions.md#d174)) were answered. Since 05:03 the same day the service has had four requests at a time, with the build of [D173](../decisions.md#d173) first and that of D174 from 05:08. What `follow` gives in the service's own use is not measured, and the checks with the
model were last run with the build of [D170](../decisions.md#d170); since then three of them with this one and `-w` ([above](#option--w-with-the-whole-model-2027-01-01)).

## The ninth time, 2027-01-02 (D192, D193)

The owner asked for the fastest combination for the service here, and let it be stopped for the measurements. They ran from 00:20:16 to 02:30:18, one server at a time with the
service's options (`-t 16 -s gain -c 8`, the trained draft block as the file of `-M`, `-F`, `INFERASM_CPUS=follow`) and one thing changed, outside of a container. Each server answers two requests to warm it and then a set of requests at temperature 0, one behind the other. Eight requests
(6,364 prompt tokens, 2,240 written) where nothing else is said. All runs of a set wrote the same text, so each row is the same work done faster or slower.

| | Written, tokens/s | Prompts, tokens/s |
|---|---|---|
| As the service (batches of 128) | 39.13, 39.15, 39.22 | 289.0, 290.3, 289.4 |
| `make BATCH=256` ([D192](../decisions.md#d192)) | 39.11, 38.98, 39.20, 39.03, 39.10, 39.18 | **324.0, 324.0, 324.8, 323.9, 324.5, 323.9** |
| Batches of 512, a changed copy of the sources | 39.12 | 346.1 |
| 256, and pages of 2 MB for the copy of the weights ([D193](../decisions.md#d193)) | **40.08, 39.92, 39.93, 39.91, 39.88** | 324.1, 324.5, 323.8, 322.9, 323.1 |
| 128, and pages of 2 MB for every area from 2 MB on | 40.23 | 254.4 |
| `-t 14` | 39.41, 39.57 | 274.5, 274.8 |
| `-t 12` | 39.75 | 254.7 |
| `-t 24` | 38.14 | 288.6 |
| `-t 32`, two threads a core | 34.50 | 272.3 |
| The draft block in Q4_K | 39.02 | 288.3 |
| `-s hermes` | 39.16 | 291.3 |
| At most 2, 4 and 8 drafts a round, always as many | 34.95, 35.27, 29.84 | 289.9, 288.8, 289.0 |
| No drafts | 19.78 | 289.5 |

So nothing among the options beats what the service has. Twelve threads write 1.5% faster, since fewer of them wait for the same memory, and read prompts 12% slower. What was left to gain lay in what a pass reads, and how it finds it.

**Before and after.** The program the service ran (the build of [D171](../decisions.md#d171), `fab3e984c8b338ee`) and the one of this night (`3b528f4efc18a262`: `BATCH=256`, pages of 2 MB), in turn and then in reverse. Three sets of requests: the fourteen long Turkish ones of [the draft block's measurement](#later-that-evening-the-trained-draft-block-and-what-idle-threads-fetch), twelve that no choice of this
night was made with, and thirty in the order of the service with invented texts of the same lengths:

| Requests | | The service until now | New | |
|---|---|---|---|---|
| Fourteen long ones | prompts, 11,556 tokens | 40.8, 46.8 s | 37.2, 37.3 s | |
| | written, 3,920 | 106.4, 110.7 s | 107.4, 107.7 s | |
| Twelve others | prompts, 1,238 | 4.7, 4.9 s | 4.4, 4.4 s | |
| | written, 3,300 | 81.6, 85.0 s | 82.7, 82.9 s | |
| Thirty in the order of the service | prompts, 5,732 | 19.6, 19.7 s | 18.1, 18.4 s | |
| | written, 255 | 1.44, 1.47 s | 1.28, 1.31 s | |
| All, both runs | | 523.1 s | 503.2 s | 4% less |

The prompts are read 10% faster in the first round of the first set (25% in the second, in which something slowed the old program) and 8% in both of the last. What was written shows nothing in these runs: a conversion of another program took a cpu and its share of the memory while they ran, and the program of the service itself wrote 4% less in its second run than in its first. The large pages alone, in turn with the same program without them,
give 1.8 to 2.4% in every pair ([D193](../decisions.md#d193)).

**What did not get an answer.** `INFERASM_MEM=copy`, with all weights in large pages, was begun and ended after a minute, when another program of the machine began to compute: the rule of the window gives the machine back then. It would take 22 GB more from the other programs for good.

*Installed in the service* at 02:30:18 the same night, as the owner had decided for a build that changes no text and passes its checks. The start script is the one of before, so its weights are no longer locked in memory: the trial of `-w` in the service, which had begun at 10:24 on 2027-01-01 and was to last until
2027-01-04, ended with it. It was healthy at 02:30:49, two requests were answered, and the kernel gave 2,434 MB in large pages. The program and the script of before are kept beside the measurements. What the new build gives in the service's own use is not measured.

*The trial of `-w` in the service*, from 10:24 on 2027-01-01 to 00:19, a sample every 30 s, 1,666 of them: no request reached the service, so it says nothing of what `-w` gives in busy hours. On the quiet machine 23,651 MiB were locked at the start and 13.8 to 15.3 GiB
could be had (14.4 in the middle). Nothing was written to the swap, which held 47 GiB of other times, and 1.2 GiB came back from it; no sample shows a program waiting for memory, and the service was not started again.

*The second trial of `-w` in the service*, with the build of [D193](../decisions.md#d193), from 06:46 to 19:44 on 2027-01-02, 1,554 samples. It was to last until 2027-01-04, 18:00, so that a working day is in it, and ended before by a limit of the script that watched it.
**One request reached the service**: 1,564 tokens of prompt in 4.7 s and 320 written at 57.2 tokens/s, in a quiet ten minutes. So the busy hours are still not measured.
The other programs had 13.5 GiB in the middle and 5.3 at the least; the longest wait for memory of all programs together was 4.3% of five minutes, and none of the service's own in any sample. About 4.1 GiB were written to the swap and 2.7 came back.

The limit was "a program was ended for want of memory", and it was drawn too wide. The script read `oom_kill` of `/proc/vmstat`, which also counts a program that is ended at the limit of its own container or session. The count went from 3 to 6 by 19:48. In both groups that hold the six (`memory.events` of the system's services and of
the user's session) `oom` is not below `oom_kill`, which is how ends at a group's own limit look; when the whole machine has no memory left, `oom` does not rise. 13.4 GiB could be had in the sample that ended the trial, 5.3 in the one before. Which programs they were cannot be read without the rights of the administrator. The service went back to running without `-w` at 19:45:29, healthy.

## Checks

On 2027-01-02, with the service stopped, the build of [D192](../decisions.md#d192) and [D193](../decisions.md#d193) with `BATCH=256` (`3b528f4efc18a262`) and the trained draft block: T-BATCH, T-AGAIN (16), T-TWO (5), T-DECIDE (35), T-ISA, T-SPEC (95) and T-SRV (128, with `CHECK_SLOW=5`) pass,
and T-PART (18) after a correction of the check; T-PART passes with the build of 128 as well. Not run: T-TOK, T-FWD, T-CHAT, T-CTX, and here none of the checks without a model.

On this machine, 2026-12-27, on the build that went into `main` (D103, build
`86526bc119f0eb8c`): everything in `make check-nomodel` but T-MACHO passes, T-MACEMU as a whole
included, and with the model T-ISA (the logits of 48 tokens the same with avx, avx2 and avx512),
T-CHAT, T-BATCH, T-TWO, T-SPEC, T-SRV and T-AGAIN. The checks with the model run
one at a time here. With two to four engines at once the memory did not suffice (27 GB in the
swap): `/health` took 8 to 20 s where T-SRV allows 5, and the idle server was still waiting for its
own pages when the file of kept conversations should have been there. Not run: the checks against llama.cpp
(T-TOK, T-FWD), which is not installed here, and T-MACHO (`llvm-objdump` is missing).

On 2026-12-28 the build of [D111](../decisions.md#d111): what ran, what failed as it did before, and what did
not run stands there.

The same day the build of [D112](../decisions.md#d112) (`9280815a9cbc5fbc`), one check at a time: T-AGAIN with
`MTP` and without, T-TWO, T-DECIDE, T-ISA; T-SPEC and T-BATCH on the same program with another identity;
T-SRV but for the two checks of the idle server, as before; `make -k check-nomodel` but for T-MACHO and
T-STUB. T-STUB counts the chunks a waiting stream gets in 1.5 s and found 8 where 7 are allowed: in six
runs in turn three times with this build and five times with the sources of before it. Not run: T-TOK,
T-FWD, T-CHAT (no jinja2 for the Python of the checks), T-CTX.

The same day the build of [D114](../decisions.md#d114), first as `0457d60071ce1c7e` and then, with the sources of
D113 under it, as `a80c6e77a3ede969`, one check at a time, each with a time limit: T-AGAIN, T-TWO, T-DECIDE,
T-BATCH, T-ISA and T-SPEC with both; T-SRV with both but for the two checks of the idle server, as before;
`make -k check-nomodel` with the first but for T-MACHO, and with the second but for T-MACHO, T-DNCHAT (no
jinja2) and the two checks of T-STUB that count chunks in 1.5 s (8 where 7 are allowed, as with the build of
D112; the whole of T-STUB passed in two of three runs after that). Not run: T-TOK, T-FWD, T-CHAT, T-CTX.

In the night after it the build of [D116](../decisions.md#d116) (`d675bed31da72134`), beside that other work
and the service's requests, which came every seven minutes: T-PART (new), T-AGAIN, T-TWO,
T-DECIDE and T-ISA pass; `make -k check-nomodel` but for T-MACHO, T-DNCHAT and the two counts of T-STUB, as
before, with T-PLACE under GNU ld 2.46; T-BATCH but for its run with the lookup tables copied, which was ended
(above); T-SPEC for six of its seven prompts, 77 comparisons and none wrong: for the prompt beyond 2051
tokens the run without drafts did not end within the 600 s the check gives one command (the machine was 44 GB
into its swap, load averages of 37 to 60). T-SRV was begun then and ended at once; it is not run with this
build. A check stands still here while the service has requests and goes on 20 s after the last
(`build/checks_pause.sh`); T-SPEC stood still once, for 20 s. Not run: T-TOK, T-FWD, T-CHAT, T-CTX. The build
that is published has the sources of [D115](../decisions.md#d115) under it (`da14184d4b57701c`): T-PART passes
with it here (2026-12-29, 01:23 to 01:27, a load average of 4 when it began). Its other checks with the model
waited for a load average below 8, 20 GB that can be had without the swap and an idle service, each of them
(`build/night3.sh`; the first runner asked for 24 GB, which the machine did not have for an hour and a half),
and the other work came back during each: T-AGAIN passes (03:04 to 03:11); T-SPEC passes for all seven
prompts, 95 comparisons (03:25 to 04:04, a load average of 56 in between); T-SRV passes but for the two
checks of the idle server, as with every build here (04:30 to 04:50, 118 checks). A run of T-SRV before that
one (04:07 to 04:28) had a third check wrong, `/health` while a prompt is processed: 20.68 s where 5 are
allowed and 0.39 s were measured with the build of D114. The server's own lines of that run show the machine,
not the build: 14.3 s for a prompt of 28 tokens and 6.6 s for its two tokens, 126 s for a prompt of 3,932
tokens of which 3,906 were kept, the long request of that check done after 112 s where it takes 24. In the
second run the same check has 0.14 s, the short request is done after 4 s and the long one after 24. No check
stood still for the service in these runs; it had no request while they ran.

On 2026-12-30, with the service stopped, the build of [D141](../decisions.md#d141) (`ad8e403c74d7722f`): T-AGAIN (16), T-DECIDE (35), T-PART (18), T-SPEC (95),
T-SRV (125) and T-TWO (3) pass, the two checks of the idle server that failed with every build here among them. With the `main` of that evening
(`02c35d862b8c0d17`) T-AGAIN alone was run, and passes. Not run: T-TOK, T-FWD, T-CHAT, T-CTX, T-BATCH, T-ISA.
The same build with the draft block of [D85](../decisions.md#d85) as the file of `-M`: T-AGAIN (16) and T-SPEC (95) pass; T-SRV was not run with it.
On 2026-12-31 the build of [D148](../decisions.md#d148) (`a76cd2662c45914a`) with that block: T-AGAIN (16) and T-SPEC (95) pass; no other check was run with the model.
With the build of [D155](../decisions.md#d155) (`c1febba495f36e07`) no check was run with the model and eight experts; what ran with `-e 6 -E 8` stands [above](#fewer-experts-a-token).
On 2026-12-31 the build of [D165](../decisions.md#d165) (`992278335b09df7f`), the service stopped from 18:41:12 to 19:03:23: T-TWO (5), T-DECIDE and T-PART pass; T-SRV failed one case, which was wrong itself, and was ended before
its last part when another program of the machine waited for memory; T-AGAIN did not start. An earlier build of that evening (`25d85d5fdd51e3e9`) ended in its first pass for two sequences. The speed of one, two and four requests at a time stands in D165.
The same day, the service stopped from 20:46:54 to 21:21:33, the build with option `-w` as well (`8c8d2aa38d29dcef`): T-SRV, T-AGAIN, T-TWO, T-PART, T-DECIDE, T-BATCH, T-SPEC and T-ISA pass, 27 minutes together. A second run of T-SRV, with one case more, failed two others by a fault of the new lines (D165), and was ended before its last part when another program of the machine waited for memory.
The same day, the service stopped from 23:09:55 to 23:39:33, `main` with [D160](../decisions.md#d160), [D161](../decisions.md#d161) and [D165](../decisions.md#d165) (`0cacf65f56faaf4c`): T-AGAIN (16), T-TWO (5), T-PART (18), T-DECIDE (35), T-SPEC (95), T-BATCH and T-ISA pass. T-SRV: 121 pass, and the two checks of the idle server fail (no file of `-K` after 120 s, so what follows a restart did not run). From 23:10 to 23:20 `sar -W` has 2,353 pages a second into the swap, against 1,220 from 20:50 to 21:00, when they passed; the disk the file goes to was at 4%. Four requests at a time with a JSON schema each: the texts they have alone.
On 2027-01-01, the service stopped from 03:00:40 to 03:30:47, `main` with [D162](../decisions.md#d162) to [D170](../decisions.md#d170) (`194b42d6642f728c`): T-SRV (128), T-AGAIN (16), T-TWO (5), T-PART (18), T-DECIDE (35), T-SPEC (95), T-BATCH and T-ISA pass. T-SRV ran with `CHECK_SLOW=5`, which gives the idle server's file ten minutes and not two. It did not need them: 5.19 GB were written in some 89 s, 34 of these with next to nothing written at 1.7 GB. What follows a restart ran this time and passes. By two scripts outside the repository, four requests at a time with a JSON schema each, with a tool call held to its schema each, with `logprobs` each, and mixed: each gets what it has alone, the numbers of `logprobs` without a difference in the sixth decimal. Not run: T-TOK, T-FWD, T-CHAT (no llama.cpp there), T-CTX.
The same day, the service stopped from 06:09:24 to 07:00:39, the build of [D171](../decisions.md#d171) (`fab3e984c8b338ee`) with `-w`: T-AGAIN (16), T-SPEC (95) and T-SRV (128) pass ([above](#option--w-with-the-whole-model-2027-01-01)). The other checks were not run with it.
