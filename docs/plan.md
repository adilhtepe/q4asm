# Plan

Owner of milestones and open items. Mathematics: [SPEC.md](../SPEC.md).

| ID | Milestone | Done when | State |
|---|---|---|---|
| M1 | GGUF reader | T-LIST passes | Done |
| M2 | Dequantizers for all eight tensor formats | T-DEQUANT passes | Done |
| M3 | Core kernels | T-LINEAR and T-EXP pass from saved checkers | Kernels written; both have saved checkers since 2026-12-24 (`make check-exp`; `make check-linear`, on matrices the test writes, the types of the float kernel) |
| M4 | Forward pass for one token and for a batch, with state | Intermediate tensors and logits match llama.cpp within the recorded bounds | Done with the recorded deviation, accepted on 2026-12-08; batched, integer kernels, threads; independent review of the first version done 2026-12-07, findings handled or listed below |
| M5 | Tokenizer, sampler, generation, chat endpoint | Text in, text out over HTTP | Done: T-TOK, T-CHAT and T-SRV pass; `q4asm serve` answers chat requests, streams, calls tools, reuses the cached prefix. Independent review 2026-12-07, findings handled or listed below |
| M6 | Same quality as llama.cpp | Agreement with llama.cpp is as good as llama.cpp's agreement with itself | Measured on 2600 tokens, see below |
| M7 | Speed (goal: about 40 tokens/s; production llama.cpp: above 20) | Measured back to back against llama.cpp | On 2026-12-07 and 2026-12-08: 21 tokens/s plain, 22-27 with speculative decoding; 46 on text that repeats its context; prompt 65 tokens/s; back to back 1.4-2.0 times the production llama.cpp server; the ceiling of the memory bus for new text is about 41. See "Speed", [D12](decisions.md#d12)-[D14](decisions.md#d14), [D20](decisions.md#d20). Since then: the rows of the table under "Speed"; new code at 40.1 tokens/s with `-s auto` since [D81](decisions.md#d81) (2026-12-14) |
| M8 | Long context | Prompts beyond 2051 tokens use the block-sparse selection | Implemented (indexer, 98304 tokens); checked to 2600 tokens. Since [D82](decisions.md#d82) 131,072 tokens, checked with a conversation of 111,252 (T-CTX) |
| M9 | Two sequences in one pass, two requests at a time | Each sequence gets the tokens and the state it gets alone (T-TWO, and the requests at a time of T-SRV) | Done 2026-12-09 ([D34](decisions.md#d34), [D35](decisions.md#d35)); see [M9](#m9) below |

Goal: [D7](decisions.md#d7).

Other machines ([D87](decisions.md#d87), 2026-12-24): one branch and one build, which finds
the machine when it starts. Verified on the laptop (Core Ultra 5 225H): T-ISA and the
checks that need no llama.cpp tree, state in
[machines/laptop.md](machines/laptop.md#what-is-verified). The build of
[D90](decisions.md#d90) (2026-12-25) has run there without the model only: `make
check-nomodel`, the first part of `make check`, passes. Not yet: `make check` on the
server with this build (T-TOK and T-FWD need its llama.cpp tree) and a measurement there
against the build that was measured last, `74a29ad` ([D89](decisions.md#d89): the commit
after it moved the kernels, since D89 the code behind `src/main.s` lies a page further,
and since D90 the constants and variables too);
the first run on the MacBook (T-MAC). These and what else is open on each machine are in
the list under [Open](#open).

## Speed (2026-12-07, 24 threads, production idle unless noted)

| Step | Generation, tokens/s |
|---|---|
| f32 reference path, 1 thread | 0.5 |
| integer kernels, 24 threads | 7.8 |
| expert products as two jobs, f32 fallback threaded | 10.3 |
| vector exp, delta rule and attention heads on threads | 15.9 |
| row jobs per NUMA node, private weight copy, Q8_0 rearranged, post-ops | 20 |
| speculative decoding with the MTP block (same output) | 21-26 |
| copy drafts, on text that repeats its context ([D17](decisions.md#d17)), K-quant kernels for several activations ([D18](decisions.md#d18)) | 40 on a file written again; 22-26 on new text |
| per-token work of a batch on the worker threads ([D19](decisions.md#d19)) | 44.7 on a file written again; prompts 65 |
| copy drafts from earlier answers of the server ([D32](decisions.md#d32)) | 38 on a task done before in another conversation, 56 on a request asked again |
| prompt batches of 64, the mixer's norms ([D38](decisions.md#d38)) | prompts 77 (980 tokens); generation 31.2 on new code |
| Qwen's updated draft block from a file of its own, `-M` ([D39](decisions.md#d39)) | generation 31.9 on new code, 25.4 on Turkish, 56.7 on the rewrite (2026-12-09; 31.4, 25.2 and 56.5 with the old block in the same runs) |
| the draft head as a matrix of its own, half on each socket ([D40](decisions.md#d40)) | generation 32.6 on new code, 26.0 on Turkish, the rewrite unchanged (2026-12-10; 31.7 and 25.5 before, in the same runs) |
| the draft head on the tokens of a list, `-F data/draft-ids.txt` ([D41](decisions.md#d41)) | generation 28.3 on Turkish (26.0 before, in the same runs); new code and the rewrite unchanged |
| a third draft while first drafts are mostly right, `-s 3` by default ([D42](decisions.md#d42)) | generation 33.0 on new code, 28.6 on Turkish (32.5 and 28.4 before, in the same runs); the rewrite unchanged |
| the delta rule of a batch in quarters of heads ([D43](decisions.md#d43)) | generation 33.4 on new code, 28.9 on Turkish, 57.1 on the rewrite, 37.9 on a request close to an earlier answer (2026-12-10; 32.8, 28.4, 55.4 and 36.9 before, in the same runs) |
| the feed-forward half's work for a single token beside the shared expert's products ([D44](decisions.md#d44)) | plain decoding 124 million cycles a token, 22 passes/s (127 before, in the same runs); with drafts and prompts unchanged (2026-12-10) |
| prompt batches of 128 ([D48](decisions.md#d48)) | a prompt of 17,327 tokens through the server in 238-243 s, 72 tokens/s (246 s, 70 before); generation unchanged (2026-12-10) |
| checkpoints spread over the whole sequence ([D49](decisions.md#d49)) | a new conversation with the system prompt of an earlier one of 9,735 tokens: 2,048 of 2,154 tokens from the cache, none before (2.4 s instead of 28.3 s; 2026-12-10) |
| a pinned checkpoint 128 tokens before where a new conversation parts ([D50](decisions.md#d50)) | the third of three conversations with the same system prompt and a line of their own: 2,707 of 2,870 tokens from the cache after the second grew to 14,427 tokens, 2,560 before; in a simulation of the framework's sessions of 2026-12-10, 550 tokens processed again at the start of a new session on average instead of 2,160 (2026-12-10) |
| a draft joins a round by the share of such drafts that are right (a table by depth and probability, multiplied along the chain) against what its position adds to the pass; a copy starts as rounds the draft head checks and runs without draft steps once it has held for 16 tokens: `-s gain`, an option ([D84](decisions.md#d84)) | a fresh server each start, `-M -F -P`, three starts, `-s auto` and `-s gain` in turn, two or three foreign processes busy the whole night, medians: sixteen requests by the server's own timers, new code 41.95 against 44.51 tokens/s, English prose 29.42 against 30.44, Turkish prose 28.50 against 28.54, the file written again 72.03 against 72.74, an English text written again 72.26 against 71.32, the same requests asked again 73.10 against 73.85; eight fixed prompts of 220 tokens at the client, code 37.52 against 40.92 and Turkish 29.32 against 31.16; a synthetic context of 102,000 characters, code 43.31 against 46.65 (a routine copied out of it 45.60 against 45.20), Turkish 30.84 against 31.88; one answer per prompt in all runs; `make check` passes (323 checks); the service stays on `-s auto` |
| the file of `-M` can bring the table of `-s gain` for its block (the key `q4asm.gain.cal`); a draft block trained on this machine on 1,404 synthetic requests answered by the model, the model's own weights untouched ([D85](decisions.md#d85)) | the first draft right on 69.8% of Turkish positions kept apart (63.8% with the downloaded block), 91.3% of code (90.6%); a fresh server each start, `-s gain -M -F -P`, three rounds in turn, at most four foreign processes busy, medians at the client, the downloaded block against the trained one with its table: eight fixed prompts of 220 tokens, code 40.02 against 42.73 tokens/s and Turkish 30.81 against 33.40; ten Turkish prompts 31.46 against 34.02; eight new prompts of 512 tokens, code 45.07 against 44.49 and Turkish 35.16 against 35.90; sixteen requests 36.61 against 38.08; sixteen with copies 54.35 against 55.20; the 20 copy requests 63.05 against 63.23; a context of 102,000 characters 41.84 against 43.57; again with the final build: eight fixed prompts, code 41.21 against 43.33 and Turkish 31.50 against 33.72; eight new prompts, code 44.98 against 45.54; one answer per prompt in all runs (2026-12-18) |
| a draft head in two stages (16,384 rows, then the rest of 32,768), a longer draft list, kernels for passes with drafts, higher first thresholds of `-s gain` ([D86](decisions.md#d86)) | best round of each prompt: code 46.75 against 45.47 and Turkish 35.39 against 34.91 on the eight fixed prompts, 45.06 / 44.20 and 34.66 / 34.32 on eight others; a disturbed night, to be repeated |
| the model reasons before it answers when a request asks for it: `reasoning_effort`, `enable_thinking`, `chat_template_kwargs`; the reasoning comes back as `reasoning_content` ([D83](decisions.md#d83)) | T-CHAT: 33 requests rendered as the model's own template renders them, 20 of them with an effort named in one of the ways the server reads; T-SRV: ten cases with the model, among them the same reasoning and content from a stream and in one document, an answer cut inside its reasoning, reasoning before a tool call. With the reasoning sent back, the next turn takes 205 of 230 prompt tokens from the cache (210 of 236 without reasoning), without it 42 of 217. The standard workloads, three rounds, and the answers of the sampled replay as before; `make check` passes (2026-12-14) |
| the context limit raised from 98,304 to 131,072 tokens ([D82](decisions.md#d82)) | T-CTX: a conversation of 111,252 tokens processed in 1,189 s (93.5 tokens/s) and answered with the code word of its first lines and the one behind position 98,304; ended and started again without drafts, the server takes 111,104 tokens from the file of kept conversations and gives the same answer; a prompt beyond the limit gets status 400. A file of kept conversations written by a build with the old limit is read. `make check` passes; the standard workloads, three rounds, and the answers of the sampled replay as before (2026-12-14) |
| the drafting thresholds and the depth follow the share of rounds whose first draft was right, and the draft head follows the answer's tokens: `-s auto`; `-s 4`; the tokenizer merges long pieces eight symbols at a time ([D81](decisions.md#d81)) | a fresh server each start, `-M -F -P`, three starts, `-s auto` and the default in turn, the server's own timers (all tokens of an answer over the time from the end of the prompt; medians): the rewrite 5,542 ms against 5,606 (72.2 tokens/s against 71.4), new code 5,481 against 5,968 (40.1 against 36.9), Turkish 7,292 against 7,463 (30.2 against 29.5), a request close to an earlier answer 5,032 against 5,148 (43.7 against 42.7), English prose 7,433 against 7,382 (29.6 against 29.8; 0.6% slower by the means), the same requests asked again 73 to 78 tokens/s against 72 to 77; the prompt of the rewrite (1,387 tokens) 102 to 104 tokens/s, the short prompts 72 to 97. At the end of three conversations of 65,000 to 72,000 tokens: with the framework's sampling 36,353 ms against 38,348 (medians of four rounds, -5.2%; 41.5 tokens/s against 39.4), the same answers; at temperature 0 7,414 against 7,522 (three rounds, -1.4%; 43.7 against 43.1). Three short conversations with sampling: 41,040 against 41,346 (-0.7%). The new build with the default options against the build before, three rounds: prompt -0.2%, 100 tokens after it -0.4%, drafted code and plain decoding -0.5%; a new message at the end of the long conversations 47,081 ms against 47,364 (means of three rounds); a prompt of 17,325 tokens through the server 179.1 s against 179.0 (another session's tests ran beside both). T-SPEC with `-s 4` and `-s auto`: the same tokens and state as without drafts. English prose stands against `-s auto` by the rule of 0.5%; it was decided to run the service with it all the same, for the 5.2% of its conversations (2026-12-14) |
| the model file checked as it is read: lengths, counts and offsets against the end of the file, tensor types, data inside the file, tokenizer sizes, tensor shapes ([D80](decisions.md#d80)) | T-GGUF: 29 damaged or hostile files each stop the program with their message; `make check` passes; the binary's products and output unchanged |
| the three requests of `tests/bench_requests.py` measured again after [D75](decisions.md#d75) to [D78](decisions.md#d78) | a fresh server each time, `-M -F -P` as the service runs, two starts: the rewrite 67.7 and 73.9 tokens/s, new code 38.4 and 38.6, Turkish 30.2 and 30.6, the same requests asked again 74.5 to 79.4, the prompt of the rewrite (1,387 tokens) 104 tokens/s, the short prompts 70 to 84 (2026-12-13) |
| the draft head's rows stored with 4 bits a weight when the output layer is Q6_K, 76 MB a draft step instead of 110; the rows that follow the conversation are decoded from the output layer in memory ([D78](decisions.md#d78)) | the standard workloads, three rounds, the whole of generation timed: drafted code -1.2%, with the model's own draft block -2.0%, drafted Turkish +0.3%, plain decoding -0.2%, the prompt +0.05%; accepted drafts 137, 114 and 83 against 137, 113 and 85; at the end of long conversations unchanged within the spread, with the framework's sampling the same answers; a prompt of 17,327 tokens through the server 173.1 s against 173.7; the states the same (2026-12-13) |
| a token with its drafts writes only the last version of the delta-rule state and keeps each token's inputs; `fwd_commit` computes the accepted version when drafts are rejected ([D77](decisions.md#d77)) | the standard workloads, three rounds: drafted code -2.5%, with the model's own draft block -2.3%, drafted Turkish -2.2%, plain decoding and the prompt unchanged; at the end of long conversations generation with drafts at temperature 0 7,921 ms against 8,060 on average, with the framework's sampling 39,308 against 40,649 (medians), the same answers; a prompt of 17,327 tokens through the server 173.3 s; the states the same (2026-12-13) |
| the Q8_0 kernel of a token and its drafts addresses the activations by the step and keeps their scale pointers in registers ([D76](decisions.md#d76)) | the standard workloads, three rounds: drafted code -1.7%, prompt and plain decoding -0.3%; at the end of long conversations generation with drafts at temperature 0 7,832 ms against 7,892 (medians, -0.8%), with the framework's sampling 39,944 against 39,962, the same answers; the long prompts there -0.6%; the state the same (2026-12-13) |
| the passes over cached Q8_0 rows take four activations each ([D75](decisions.md#d75)) | the standard workloads, three rounds: prompt -1.2%, 100 tokens after it -0.9%, drafted code and plain decoding -0.2%; the long prompts in long contexts, six rounds, 47,096 ms against 47,488 (-0.8%; medians -1.0%); generation there unchanged (40,545 against 40,485 ms with the framework's sampling, the same answers; 7,846 against 7,827 with drafts at temperature 0); a prompt of 17,327 tokens through the server in 174.2 s, 99.5 tokens/s; the state the same (2026-12-13) |
| the three requests of `tests/bench_requests.py` measured again after [D68](decisions.md#d68) to [D74](decisions.md#d74) | a fresh server each time, `-M -F -P` as the service runs, three starts: the rewrite 66.7 to 67.7 tokens/s, new code 34.4 to 34.6, Turkish 28.2 to 28.6, the same requests asked again 67 to 71, the prompt of the rewrite (1,387 tokens) 99 to 101 tokens/s; the build before D68 beside it, two starts: 58.8 and 59.3, 32.4, 27.7 and 27.8, asked again 59 to 62, the prompt 84. The server was busier with another account's work than on the days of the rows below, whose 33.4 and 29.3 are therefore not below these (2026-12-12) |
| the K kernels for several activations take two activations a step: the unpacked weights loaded once for both ([D74](decisions.md#d74)) | the standard workloads, three rounds: prompt -2.9%, 100 tokens after it -2.2%, drafted code -0.3%, plain decoding the same; the long prompts in long contexts, six rounds, 46,836 ms against 47,964 (-2.4%), 91.9 tokens/s; generation there 39,655 ms against 39,834 with the framework's sampling (medians), the same answers, and 7,798 against 7,892 with drafts at temperature 0; a prompt of 17,327 tokens through the server in 178.5 s, 97.0 tokens/s; the state the same (2026-12-12) |
| the Q8_0 kernel for a token and its drafts takes the absolute values of the weights once for all activations ([D73](decisions.md#d73)) | the standard workloads, four rounds: drafted code -2.6%, with the model's own draft block -1.6%, plain decoding -0.3%, prompt the same; generation at the end of long conversations with the framework's sampling 39,449 ms against 40,585 (medians, -2.8%), 38.3 tokens/s, the same answers, and 41.5 tokens/s with drafts at temperature 0 (40.5 before, in the same runs); long prompts there unchanged within their spread; the state the same (2026-12-12) |
| two activations a pass over Q8_0 rows in the cache: the absolute values of the weights once for both ([D72](decisions.md#d72)) | the standard workloads, two rounds: prompt -5.9%, 100 tokens after it -4.9%, drafted code and plain decoding the same; the long prompts in long contexts 48,683 ms against 50,821 (-4.2%), 88.3 tokens/s; generation there with the framework's sampling 40,661 ms against 41,186 (medians, -1.3%), the same answers, and 40.4 tokens/s with drafts at temperature 0 (40.2 before, in the same runs); a prompt of 17,327 tokens through the server in 180.8 s, 95.8 tokens/s (194.3 s in the same run before); the state the same (2026-12-12) |
| fewer instructions around the products of the K kernels: the activation's sums per 32 stored, the scales of a pair by a broadcast and two packed multiplies, the Q6_K offset from scales stored times -32 ([D71](decisions.md#d71)) | the standard workloads, three rounds: prompt -1.3%, 100 tokens after it -1.6%, drafted code and plain decoding -0.25%; the long prompts in long contexts 51,155 ms against 51,612 (-0.9%), 84.0 tokens/s; generation there unchanged with the framework's sampling (40,923 ms against 40,919), 40.1 tokens/s with drafts at temperature 0 (40.0 before, in the same runs); the state the same (2026-12-12) |
| K blocks stored with the weights of every two sub-blocks interleaved, one scale multiply for both; the float part of a pair in the middle of the next ([D70](decisions.md#d70)) | the standard workloads, three rounds: prompt -2.5%, 100 tokens after it -1.8%, drafted code -1.9%, plain decoding the same; the long prompts in long contexts 51,387 ms against 52,715 (-2.5%), 83.7 tokens/s; generation there with the framework's sampling 41,161 ms against 41,843 (medians, -1.6%), the same answers, and 39.8 tokens/s with drafts at temperature 0 (39.2 before, in the same runs); a prompt of 17,327 tokens through the server in 193.5 s, 89.5 tokens/s (199.9 s in the same run before); the state the same (2026-12-12) |
| a Q8_0 kernel for rows that are in a cache: no prefetch, the float part of a step after the fourth block of the next ([D69](decisions.md#d69)) | the standard workloads, three rounds: prompt -3.7%, 100 tokens after it -2.6%, plain decoding the same, drafted code -0.2% and +0.1% (five rounds); the long prompts in long contexts 53,204 ms against 54,667 (medians, -2.7%), 81.4 tokens/s; generation there with drafts at temperature 0 39.1 tokens/s (38.9 before, in the same runs); a prompt of 17,327 tokens through the server in 198.7 s, 87.2 tokens/s (207.3 s in the same run before); the state the same (2026-12-12) |
| the values of every four Q8_0 blocks interleaved in the private copy, the quantized activation in the same order, so that the sums of the blocks need no horizontal adds ([D68](decisions.md#d68)) | the standard workloads, three rounds: prompt -3.1% (and -2.6% in a second series, where a control build with only the code moved ran at +0.2%), 100 tokens after it -1.9%, drafted code -0.7%, plain decoding -0.3%; the long prompts in long contexts 54,489 ms against 55,742 (-2.2%), 79.5 tokens/s; generation there with the framework's sampling 42,193 ms against 42,592 (-0.9%), the same answers, and 38.6 tokens/s with drafts at temperature 0 (38.3 before, in the same runs); a prompt of 17,327 tokens through the server in 209.7 s, 82.6 tokens/s (217.0 s in the same run before); the state the same (2026-12-12) |
| the sum of the values in attention from half floats converted once, two heads a pass ([D67](decisions.md#d67)) | the same long prompts, three rounds: 55,814 ms against 56,997 (-2.1%), 77.6 tokens/s; generation there with the framework's sampling 42,804 ms against 43,116 (-0.7%), the same answers, and 38.4 tokens/s with drafts at temperature 0 (37.9 before, in the same runs); the standard workloads: prompt -1.1%, 100 tokens after it -1.5%, plain decoding -0.2%, drafted code +0.05%; the state the same (2026-12-12) |
| the pool scores of the indexer for 8 tokens at a time from queries laid side by side, the four heads of a score together ([D66](decisions.md#d66)) | a new message of 4,330 tokens at the end of three conversations of 65,000 to 72,000 tokens, three rounds: 56,880 ms against 59,563 (-4.5%), 76.1 tokens/s (72.7 before, in the same runs); a prompt of 17,327 tokens through the server in 214 s, 81 tokens/s (220 s in the same run before); generation there and the standard workloads unchanged; the state the same (2026-12-11) |
| the first bytes of sixteen tokens at a time against the set of the grammar's reader ([D65](decisions.md#d65)) | the same requests and sampling, three rounds: 43,505 ms against 43,899 (-0.9%), 34.7 tokens/s; at temperature 0, 37.9 tokens/s (37.6 before, in the same runs); the answers the same (2026-12-11) |
| the tool of a tool call looked up once a call, not before every token ([D64](decisions.md#d64)) | the same requests and sampling, three rounds: 43,979 ms against 44,525 (-1.2%); the answers and the drafts the same (2026-12-11) |
| the sampler under the tool grammar: tokens dropped by their first byte before the grammar's reader is asked, and the scan of the logits eight at a time ([D63](decisions.md#d63)) | with [D62](decisions.md#d62): three requests in contexts of 64,816 to 71,764 tokens with the framework's tools and sampling (temperature 1.0, top_k 20, top_p 0.95; four seeds, 1,510 tokens), three rounds: 44,357 ms against 47,722 (-7.1%), 34.0 tokens/s; at temperature 0, 37.1 tokens/s (36.4 before, in the same runs); the answers the same; the standard workloads unchanged (2026-12-11) |
| the draft block's attention cache filled without computing its attention ([D62](decisions.md#d62)) | the same three requests: plain decoding, four rounds, 16,480 ms for 324 tokens against 16,808 (-2.0%); with the framework's sampling, three rounds, 46,936 ms against 47,802 (-1.8%); the drafts and the state the same (2026-12-11) |
| every matrix below 4 MB as one chunk a thread in a prompt batch, not fixed shares in parts ([D61](decisions.md#d61)) | a prompt of 2,700 tokens 104,324 million cycles against 106,802 (-2.3%, three rounds); 100 tokens after it -1.6%; drafted code and plain decoding unchanged; through the server a prompt of 17,327 tokens in 218 s, 79.4 tokens/s (238-243 s with D48) (2026-12-11) |
| guided chunks: the last chunks of a row job of a prompt batch shrink to a quarter ([D60](decisions.md#d60)) | a prompt of 2,700 tokens 106,239 million cycles against 107,451 (-1.1%, three rounds); 100 tokens after it -1.2%; drafted code and plain decoding unchanged (2026-12-11) |
| float rows in groups: every activation of a prompt batch with all rows a thread has, two rows at a time ([D59](decisions.md#d59)) | a prompt of 2,700 tokens 107,153 million cycles against 108,555 (-1.3%, three rounds); 100 tokens after it -0.6%, drafted code -0.3%, plain decoding unchanged (2026-12-11) |
| the copies of a conversation switch on all threads, `par_copy` ([D58](decisions.md#d58)) | the same three requests, each coming back to a kept conversation of 64,816 to 71,764 tokens, three rounds: the prompt (48, 24 and 84 new tokens) answered after 1.07, 0.76 and 1.62 s against 3.37, 2.04 and 2.92 s; generation unchanged (2026-12-11) |
| the last 2,048 rows of the draft head take the tokens of the prompt the head does not hold, `mtp_follow` ([D57](decisions.md#d57)) | the same three requests, with drafts, four rounds: 22,027 million cycles against 22,614 (-2.6%), 324 tokens in 8.92 s against 9.15 s (36.3 tokens/s against 35.4); plain decoding unchanged (2026-12-11) |
| the 512 best pools of full attention found in two passes over the scores ([D56](decisions.md#d56)) | three requests of the agent framework with contexts of 64,816 to 71,764 tokens, their state from a file, 324 new tokens: plain decoding 43,822 million cycles against 44,450 (-1.4%; 19.2 tokens/s against 18.9), with drafts 22,548 against 22,765 (-1.0%; 35.5 against 35.2 tokens/s), three rounds (2026-12-11) |
| float rows dequantized once for all activations of a batch, `kern_float_m` ([D55](decisions.md#d55)) | a prompt of 2,700 tokens 108,554 million cycles against 110,794 (-2.0%, four rounds); drafted code -0.5%, plain decoding unchanged (2026-12-11) |
| rows of the lookup tables asked for ahead and fetched on the threads, a warm-up pass at start, the tables in memory with `-P` ([D54](decisions.md#d54)) | generation of text the server never saw: English 28.1, new code 33.4, Turkish 29.3, a request close to an earlier answer 38.2 (20.7, 27.4, 21.2 and 34.0 on first contact before; 26.9, 32.1, 28.3 and 37.7 once the rows were in the page cache), the rewrite 57.3 (56.9); a prompt of new text 80,020 against 97,445 million cycles (2026-12-11) |
| the checkpoint a parting request went back to pinned ([D53](decisions.md#d53)) | a prompt of 59,175 tokens asked again twice with another end of 1,700 tokens: the second from 59,136 in 27 s, 55,040 in 93 s before; 1,750 new tokens in 23.8-27.0 s after a context of 2,000, 17,000 or 59,000 tokens (2026-12-11) |
| the ends of the last six prompts kept among the checkpoints ([D52](decisions.md#d52)) | a request that goes back four turns in a conversation of 9,088 tokens: 3,906 of 3,932 tokens from the cache, 3,584 before; the framework's 36 requests of the evening of 2026-12-10 replayed through the rules: 71,803 tokens to process instead of 76,073 (2026-12-10) |
| a further draft only after one at least 0.95 probable ([D51](decisions.md#d51)) | generation 29.1 on Turkish, 38.1 on a request close to an earlier answer (28.2 and 37.6 before, in the same runs); new code, English and the rewrite unchanged (2026-12-10) |

Where a token's time went when this page was first committed, on 2026-12-08 (millions of
cycles, about 147 in total): hyper-connection mixers 21, linear attention 50, full
attention 12, feed-forward 40-46, output layer 15. Since [D44](decisions.md#d44)
(2026-12-10, the row above) a pass of one token costs 124 million cycles;
[D84](decisions.md#d84) counts with the same number.
Limit and options: [D12](decisions.md#d12).

Agreement with llama.cpp on a 2600-token text (argmax of every position): llama.cpp with
batch 256 against itself with batch 8: 95.5% (positions 1000-2051), 98.0% (2051-2600);
q4asm against llama.cpp: 95.6% and 96.9%. A tool-using conversation renders to the same
445 prompt tokens in q4asm and in the production server.

Back to back against the production llama.cpp server (same machine, one after the other,
temperature 0, each request once, 2026-12-07, final build; the production server runs with
its own speculative decoding, ngram-mod and draft-mtp):

| Request | llama.cpp: prompt, generation, whole request | q4asm: prompt, generation, whole request |
|---|---|---|
| A 430-token file written again with one name changed (372 tokens) | 45.7, 23.3 tokens/s, 25.1 s | 64.3, 44.6 tokens/s, 15.0 s |
| New code (220 tokens) | 33.5, 16.3 tokens/s, 14.5 s | 61.8, 26.3 tokens/s, 9.1 s |
| Turkish prose (220 tokens) | 32.4, 15.4 tokens/s, 15.3 s | 63.1, 22.1 tokens/s, 10.6 s |

(The llama.cpp column was measured an hour before the q4asm column of this table; a
q4asm run right after it gave 39.6, 25.6 and 22.2 tokens/s, before [D19](decisions.md#d19).)

With the attention rework of [D20](decisions.md#d20) (2026-12-08, same three requests,
two runs, `tests/bench_requests.py`): generation 46.3 and 46.8, 26.4 and 27.1, 22.2 and 22.6
tokens/s. The gain of D20 grows with the context: after a 3874-token prompt, prompt
processing went from 58 to 66 tokens/s and generation from 19.8 to 22.6 tokens/s
(`gen` on the command line, cycles of the forward passes). After
[D21](decisions.md#d21), later the same night and on a slower stretch of the server:
46.5-46.8, 27.1-27.2 and 22.1-22.3 tokens/s; the build before it, alternating with it:
46.2-46.3, 26.8 and 22.0. Through the server, a prompt of 14477
tokens (`tests/bench_long.py`): 249 s, 58 tokens/s, then 300 tokens at 20.7 tokens/s; the
same request again takes the prompt from the cache and generates at 22.0 tokens/s.

Perplexity of a 2600-token text (`tests/nll_check.py`; llama.cpp with batches of 8 and of
256 tokens): positions 0-1000: q4asm 4.468, llama.cpp 4.481 and 4.534; 1000-2051: 2.823,
2.839 and 2.823; 2051-2599: 1.560, 1.559 and 1.529. q4asm lies inside or next to the range
of llama.cpp's own two results in every part.

Where the goal of about 40 tokens/s stood on 2026-12-08: passed on text that repeats its
context (edits, files written again, quotations: 44.7), where up to 16 tokens are verified
in one pass; on new text 22-27, where one pass reads 3 GB of weights and the memory bus sets
the limit ([D12](decisions.md#d12)). With the arithmetic costing nothing that limit is
about 41 tokens/s for new text ([D20](decisions.md#d20)), so 40 there is the ceiling of
this server for these weights and not a reachable speed. Storing the Q8_0 tensors with
fewer bits does not get there either: at 4 bits generation is 11% faster and the
perplexity 4 to 13% higher ([D14](decisions.md#d14)).

48 threads (both hardware threads of every core) were tried on a batch of 32: 13% slower
than 24; and on a prompt of 2,700 tokens (2026-12-14, three rounds): 41% slower.

Since [D81](decisions.md#d81) (2026-12-14) new code runs at 40.1 tokens/s with
`-s auto`, so the goal is reached there too; prose runs at 30. With `-s gain`
([D84](decisions.md#d84), 2026-12-16, the service's setting since 2026-12-17) new code runs 6% faster than that and
prose up to 3%. A later target of 45 tokens/s on code and 40 on Turkish over HTTP: 40.9
and 31.2 on eight fixed prompts with D84; 42.7 and 33.4 with the draft block of
[D85](decisions.md#d85) (43.3 and 33.7 in the repeat); with [D86](decisions.md#d86) code
passed it on those prompts (46.75 in the best round of each prompt, 45.14 in the median)
and Turkish did not (35.39 and 34.93), on a disturbed night; that measurement is to be
repeated ([Open](#open)).

Next, as it stood on 2026-12-08 (the paragraph that [D20](decisions.md#d20) points to by
this name): nothing measured was left. The four items that remained on its list were
tried that day ([D21](decisions.md#d21)); one was adopted. Ideas
without a measurement behind them followed ([D22](decisions.md#d22)): the layout of the
pool's words and prefetching by idle threads gave 3-4%, a fixed share of the rows for
small products another 1-2%, fetches aligned with those shares, an uneven split of small
matrices and shares in eight parts another 0.2-1%. The last item of that list, the work of
one token inside the product jobs, was measured instead of built: see the end of
[D22](decisions.md#d22) for what the main thread's 11% of a pass consists of. Through the
server after these steps (2026-12-08, `tests/bench_requests.py`, two runs): generation
47.8-48.1, 28.5 and 23.8-23.9 tokens/s; prompts 57-68 tokens/s. Two more of the same kind
followed: the K kernels ask for their weights ahead (1.3-1.7%), and the last state of a
batch is written past the caches (1.2% plain, 0.2% with drafts). After them: 48.3-48.9,
28.9-29.2 and 24.2-24.3 tokens/s.

Then what a drafted position costs was measured: 47 million cycles on top of the 126 of
a pass ([D24](decisions.md#d24)). Two measures against it, helper threads for the work
per token of a token and its drafts and the delta rule of linear attention once per pass
for all tokens, made generation with drafts 5.5% and prompts 6.4% faster. Through the
server (2026-12-08, `tests/bench_requests.py`, three runs): generation 49.6-49.9,
30.1-30.5 and 25.2-25.3 tokens/s; prompts 60-73 tokens/s. With the Q8_0 kernel for
several activations (2.0% with drafts): 50.8-51.0, 30.1-31.4 and 25.1-25.9; a further
token of a pass costs 41 to 50 million cycles where it cost 49 to 62. The Q8_0 kernel
itself is at the limit of the processor's integer ports, and a change of the stored
layout and tiles for large batches did not move it (the end of D24;
[D68](decisions.md#d68) measured the layout again, on prompts, and adopted it).

Long prompts ([D26](decisions.md#d26)): about 39,000 tokens are processed at 67 tokens/s
(581 s), 3,874 at 73. The time is arithmetic of the Q8_0 and K kernels for 32 tokens per
read of the weights. The work per token that was still serial in batches (n-gram
embedding, input of the draft block, attention before its indexer) runs on the worker
threads now: 1.3% on the 3,874-token prompt. The indexer of full attention scores the
pools once per batch: 2% on the 39,000-token prompt.

## M4 slices and acceptance (fixed 2026-12-07, before the first comparison)

Command: `q4asm fwd <dump file or -> <ids,comma,separated> <model files>`; it processes the
tokens one at a time, writes named intermediate vectors to the dump file and prints the
argmax of the logits per position. Checker: `tests/fwd_check.py` (test IDs T-FWD1 for
`build/ref1`, T-FWD5 for `build/ref5`), reference: llama.cpp node dumps from `build/ref`.

Slices: (1) embedding and hyper-connection mix/combine, (2) MoE feed-forward, (3)
linear-attention block, (4) PLE and full-attention block, (5) head and logits, (6) several
tokens with state.

Acceptance, per compared node, with e = |a - r|_2 / |r|_2 (a = q4asm, r = llama.cpp):

- AC1: e <= 0.05 for every compared node of every block and for the logits.
- AC2: the eight experts chosen by the router are the same set in every block.
- AC3: the argmax of the logits is the same at every position.
- AC4: T-FWD5 holds for all five positions (state: conv windows, delta-net state, K/V
  caches, PLE history).

Exact equality is not the target: llama.cpp quantizes activations before integer dot
products and keeps K/V in half precision (SPEC.md section 14). A bound that turns out wrong
is changed only with a recorded reason, never silently.

Result (2026-12-07, `make check-fwd`):

| Test | Result |
|---|---|
| T-FWD1, one token, free expert choice | AC1 holds on 906 nodes (worst 3.2%, logits 2.6%), AC3 holds. AC2: 3 of 40 blocks choose one different expert; each swap is between experts within 1.4% of each other in the reference |
| T-FWD5, five tokens, experts forced to the reference | AC3 holds at all five positions; logits within 3.0%, residual streams within 2.9%; 4 of 4255 nodes are above 5% (worst 8.0%, `attn_v` block 23 position 1) |
| T-FWD5F, five tokens, free expert choice | Same argmax at 4 of 5 positions; position 1 gives 3177 where llama.cpp gives 314, the two are 0.063 apart in the reference logits |

Deviation from the acceptance as fixed above (accepted on 2026-12-08):

- AC2 is met only up to near ties, AC1 over several tokens only with the experts forced,
  AC3 over several tokens only up to a near tie. Reason, measured: llama.cpp does not
  reproduce itself within these bounds either ([D6](decisions.md#d6)).
- The checker therefore asserts: T-FWD1 as fixed, a swap between experts within 5% reported
  as a near tie; T-FWD5 with forced experts, 5% for residual streams and logits, 10% for
  other nodes; T-FWD5F the argmax, a difference below 0.1 in the reference logits reported
  as a near tie.
- Not compared: the node `norm` of the linear-attention blocks (the reference node is taken
  before the weight, the q4asm record after it; the next node `final_output` is compared),
  `hc_inject` after position 0 (the reference dump of that view is not valid there; the
  following `hc_combine` is compared), the head's normalized streams.

Limits of M4 as it was first built (2026-12-07, [D5](decisions.md#d5)): context up to
2048 tokens (dense causal attention, SPEC.md 9.3; the indexer keys were not stored, so
longer contexts stopped with an error); block 40 (MTP) was not run. Both are lifted: the
indexer and the block-sparse selection came with M8 (131,072 tokens since
[D82](decisions.md#d82)), and block 40 makes the drafts of speculative decoding since
[D13](decisions.md#d13).

<a id="m9"></a>

## M9: two sequences in one pass (2026-12-09, on request; done, [D34](decisions.md#d34) and [D35](decisions.md#d35))

Goal: two requests are computed together. A pass for one token costs about 126 Mcycles
and a further token of the same pass 37 to 40, so two conversations that generate at the
same time should each get about two thirds of the speed they have alone, where taking
turns gives each a half. Rule as everywhere: every sequence gets exactly the tokens it
gets alone (same state checksum).

What a sequence has in the model, and the plan for each (`model.s`):

| Per sequence | Today | In a pass of two |
|---|---|---|
| state sets (17, `sets`, `sv_tab`: token t reads set t and writes t + 1) | one group | a group per sequence; per token of the batch a set to read and a set to write |
| position (`n_past` + t) | one | per token |
| caches by position of the eleven attention blocks (`st_a`, `st_b`, `st_r`, `st_p`, through `cur_sa` .. `cur_sp`) | one group | a group per sequence; per token the pointers of its sequence |
| the two last tokens (`prev1`, `prev2`), the MTP hidden state (`mtp_h`) | one | per sequence |
| the chain of the delta rule in a batch (`delta_job_b`) | through all tokens | starts again at the first token of the second sequence |

Steps, each ending with `make check`:

1. `model.s`: the per-token tables in place of `sv_tab` and `n_past + t`, still one
   sequence. Nothing may change (checksums).
2. A second group of sets and caches, `fwd_batch` for two runs of tokens, commit and MTP
   per sequence. Test: a command that generates from two prompts at once; each text and
   state checksum equals that of generating alone.
3. `gen.s`: the sequence, its checkpoints and its drafts per sequence.
4. Server: two requests in flight, their passes merged when both generate; a prompt is
   still processed alone, in turn with the other's tokens.

Open after it, and counted in the list under [Open](#open): a pass for a prompt batch and
the other request's token together (the batch layout allows it, the big-batch rule of the
state sets is still one flag for the whole batch); the passes of the MTP block of two
requests are not merged; more than two requests at a time.

<a id="open-items"></a>

## Open

The one list of what is open, as of 2026-12-25. A line names an item and links to its
record, which has the numbers. The items are grouped by what they need, and ordered within
a group: defects, robustness, engine code, checks, measurements, documents. "By reading"
marks what was found in the source and not run; for such an item this line is the record.
The eight groups of engine items that were in work on 2026-12-25 are closed by
[D90](decisions.md#d90); what they left open is in the groups below.

Limits by design are not in the list: the context of 131,072 tokens, batches of at most
128 tokens with 17 state sets, how checkpoints and kept conversations work, the three
routes, what a request that reasons cannot have, the options and values that are refused,
one model architecture, AVX and F16C as the least processor, no allocator, one q4asm at a
time on the server and threads that are not pinned on macOS are stated in
[usage.md](usage.md) (Server, Options, Limits),
[hardware.md](hardware.md#running-it-on-another-machine),
[architecture.md](architecture.md#memory),
[machines/dl360p.md](machines/dl360p.md#rules-for-working-on-this-machine) and
[machines/mbp2019.md](machines/mbp2019.md#what-follows-from-the-processor).

The AArch64 port has its own plan, [arm64.md](arm64.md); it is here with one line for each
open milestone, [below](#the-aarch64-port).

### Needs the server

`make check` with its llama.cpp tree and its draft-block file, a measurement (a quiet
machine, two builds in turn), the memory for a private copy of every matrix (34 GiB), or
two memory nodes. The rules of the machine:
[machines/dl360p.md](machines/dl360p.md#rules-for-working-on-this-machine).

Robustness:

- With two groups of cpus each takes half the threads whatever its size, so a mask that
  leaves two cpus of one node and twelve of the other puts seven threads on the two;
  nothing is announced ([usage.md](usage.md#the-machine)).

Engine code:

- A part of a prompt and the tokens of the other request in one pass: today they take
  turns, 32 prompt tokens and then eight passes of the generation; whether one pass pays
  is for the measurement of D88 ([M9](#m9), [D35](decisions.md#d35),
  [D88](decisions.md#d88)).
- The passes of the draft block of two requests are made per request, not merged
  ([M9](#m9), [D35](decisions.md#d35)).
- The indexer pools its raw keys token after token, in order; no entry gives what that
  costs in a long prompt ([D26](decisions.md#d26)).
- The pooled keys spread over both sockets, with a prefetch: not adopted, because the
  difference lay inside what the runs differ by on a bus shared with another server; not
  measured again ([D56](decisions.md#d56)).
- The keys of the cell scores converted inside the first pass: not built, 0.15% of a
  prompt by the count of the kernel alone ([D67](decisions.md#d67)).
- Generation with copy drafts is 0.4% slower since the larger activation slots of
  batches of 128; no place for the slots was found that gets it back
  ([D48](decisions.md#d48)).
- `-s hermes` weighs drafts by the cycles that passes take, from fixed starting values
  measured on the server; a pass that takes more than twice the value of the moment is left
  out of the mean. Where every pass takes that long, the starting values stay for the whole
  request and the weighing is wrong there. Speed only; found by reading
  ([D91](decisions.md#d91)).
- The copy for a request that waited ([D92](decisions.md#d92)) moves the caches twice, through
  the spare place. A direct copy between the caches of the two fibers would need neither the
  second pass nor that memory; the stub model of T-STUB cannot check it.
- What a long prompt had read when it gave way is dropped when another conversation is kept
  before its next turn, since it is short ([D93](decisions.md#d93)): below 4,096 tokens are
  read again. A mark that ranks it by its age would keep it.
- A request in the queue gets no sign of life, nor does a stream while it has given way. A
  request that waits on the second fiber does not give way to short ones
  ([D92](decisions.md#d92)).
- Kernels, each worth at most 1 to 2% by its share of the time, found by reading
  (2026-12-26) and not tried: Q6_K experts through `kern_head_quad`; the pooled keys of the
  indexer, the routers and the indexer's projections in shorter types; fewer candidates
  before the choice of the pool.
- Nothing deletes the requests the service saves with `-L`, nor old releases or unused files
  of `-k` (`deploy/install plan` names the last); the requests are about 100 MB a day at the
  traffic of 2026-12-10
  ([machines/dl360p.md](machines/dl360p.md#rules-for-working-on-this-machine)).

Checks:

- The builds of [D92](decisions.md#d92) and [D93](decisions.md#d93) have not loaded the
  weights: T-ISA with the model, T-FWD*, T-BATCH, T-TWO, T-SPEC, T-SRV and T-AGAIN. Beside
  them: two long prompts with a common beginning at temperature 0, each against its answer
  alone (a fault in the copy would give wrong text without an error); the time of the copy
  and the memory it takes; the parallel copy of a checkpoint.
- The first real `deploy/install apply` (T-INSTALL uses stand-ins for systemd). On the
  development server four drop-ins replace the unit's command line and must be moved away
  first, by a decision of the owner; then `apply`, `status`, `rollback --restart` and a
  server made to fail, with the times and the memory of the process beside the numbers
  `plan` printed. The speeds behind its two timeouts (75 MB/s written, 200 MB/s read) are
  guesses ([D94](decisions.md#d94)).
- `gen` with an overlay of `tools/q8_convert.py` against the converted whole file (same ids
  and state checksum), and a perplexity comparison as in [D14](decisions.md#d14) before the
  conversion is recommended for other models ([D95](decisions.md#d95)).
- With the real model the changes that came with [D91](decisions.md#d91) are checked by hand
  only: a long prompt that gives way (`tests/latency_queue.py`; with a stub model T-STUB) and
  the reuse of a system prompt (`tests/prefix_latency.py`). Nothing checks the n-gram tokens
  in the file of kept conversations.
- T-SRV has no case for a stop after an idle write, when the file must keep its time
  ([D93](decisions.md#d93)).
- `make check` on the server runs the `-M` cases of T-SPEC and T-AGAIN with the
  downloaded draft block, the `MTP` of its `local.mk`. With the block the service serves
  they have run twice on record: alone before it was installed on 2026-12-18 (100 lines,
  [D85](decisions.md#d85)) and in the whole of `make check` with the build of
  [D86](decisions.md#d86) (2026-12-20, 341 lines); not with the build of `main`
  ([machines/dl360p.md](machines/dl360p.md#where-things-are), and its rules for the
  run).
- T-CTX is outside `make check` and has no run on record since
  [D82](decisions.md#d82), 2026-12-14 ([testing.md](testing.md#the-suite)).
- T-PPL is run by hand: no make target, no threshold that passes or fails, and the token
  ids of its text are not in the repository ([testing.md](testing.md#the-suite)).
- Beyond 2,051 tokens the block-sparse selection is compared with llama.cpp on one text
  of 2,600 tokens. Up to 131,072 the evidence is T-CTX, in which the model names two code
  words (M8 above, [D82](decisions.md#d82)).
- The 17-token run that covers the PLE history (M4 review, F2) is not a make target:
  `make refs` writes the dumps of one token and of five
  ([the record below](#reviews-and-deviations-the-record)).
- T-SRV's case for the pinned checkpoint of [D53](decisions.md#d53) passes with the rule
  before it too; the gain shows only in a run by hand at 59,000 tokens.
- T-TOK, T-FWD*, T-PPL and the 17-token run need the llama.cpp tree, a worktree of a fork
  on the server. The dumps of `make refs` and the token ids of T-TOK's texts are not
  saved in the repository, so a machine without the tree cannot run them
  ([machines/dl360p.md](machines/dl360p.md#where-things-are),
  [testing.md](testing.md#what-the-suite-needs)).
- No record compares the draft block (block 40), or how the engine drives it, with
  llama.cpp: T-FWD* compare the 40 blocks before it. It decides how many drafts are
  right, not the text ([SPEC.md](../SPEC.md), section 14, point 7).
- T-TOK for the AArch64 port, under emulation ([arm64.md](arm64.md#milestones), A5).

Measurements:

- What the empty chunks do to the requests that end without an answer
  ([D92](decisions.md#d92)): before, 210 of 2,426 in six days.
- The build of `main` against the build the service runs (`5c0134e7`, [D91](decisions.md#d91)),
  with its options, and against the build of `74a29ad`, in turn: what `d279755`, D87, D89
  and D90 (which moved the constants and variables by a page) cost or gain together, and
  whether the padding behind `src/main.s` is worth keeping ([D89](decisions.md#d89),
  [D90](decisions.md#d90)).
- The measurement of [D86](decisions.md#d86) again, on a quiet machine: it was adopted
  on the best round of each prompt of a disturbed night.
- D86, copies and requests asked again: with the old kernels the two-stage head was 2 to
  3% behind on some sets ([D86](decisions.md#d86)).
- D86, requests with a temperature above 0, whose drafts now come from half the rows
  ([D86](decisions.md#d86)).
- D86, the code it moved (22 bytes in `blas.s`, 2 in `qdot.s`) and the groups of nine of
  the delta rule: measured with the rest, not apart ([D86](decisions.md#d86)).
- The target of 45 tokens/s on code and 40 on Turkish over HTTP ("Speed" above). Code
  reached 46.75 in the best round and 45.14 in the median of D86's night, Turkish 35.39
  and 34.93; no entry names the next step for Turkish ([D84](decisions.md#d84),
  [D85](decisions.md#d85), [D86](decisions.md#d86)).
- What `tests/bench_live.py` was written for: the server's two requests at a time under
  arrivals, with and without a long prompt beside a generation
  ([D88](decisions.md#d88)).
- T-PPL has no run on record since 2026-12-08 ([D14](decisions.md#d14)), before the
  later changes to attention, the kernels and the context limit. In positions 2,051 to
  2,600 q4asm agreed with llama.cpp at 96.9% where llama.cpp agrees with itself at 98.0%
  (M6 above).
- Unexplained: with the model file's own draft block a shorter draft step did not make
  the run faster ([D40](decisions.md#d40)).

Documents:

- The state of the hardware prefetchers was not read from the processors; that both are
  on is taken from measurements ([machines/dl360p.md](machines/dl360p.md#hardware)).
- The rows of a measurement with `tests/bench_live.py` in the repository, and a test
  that makes the published tables from them again ([D88](decisions.md#d88)).
- The table and the chart of [performance.md](performance.md#where-it-stands) are of
  2026-12-14, before `-s gain`, D85 and D86; new numbers for them need the repeat of
  D86 above.
- The size of what the server copies and holds: [usage.md](usage.md#server) and
  [machines/dl360p.md](machines/dl360p.md#services) say 10.5 GB of weights copied and
  about 11 GB held, where the private copy is 22.7 GiB and the service's own memory was
  11.46 and 11.39 GiB on the two nodes
  ([machines/dl360p.md](machines/dl360p.md#constants-chosen-on-this-machine)). Which
  figure is behind has to be read there.

### Needs the MacBook

Robustness:

- The monotonic clock of the macOS layer assumes that `mach_absolute_time` counts
  nanoseconds, which holds on Intel Macs
  ([machines/mbp2019.md](machines/mbp2019.md#not-done)).

Engine code:

- Read-ahead: the layer gives its advice once for every 128 KiB, about 140 calls for the
  experts of a token in one block. What that costs is not known; `fcntl` with
  `F_RDADVISE` is what to try if it is slow
  ([machines/mbp2019.md](machines/mbp2019.md#what-follows-from-8-gb)).
- The layer drops advice other than `MADV_WILLNEED`, so `-P` cannot give the pages of
  the file back there as it does on Linux
  ([machines/mbp2019.md](machines/mbp2019.md#what-follows-from-the-system),
  [hardware.md](hardware.md#what-follows-from-the-disk)).

Checks:

- T-MAC, the first run of the program on the MacBook, and with it the speed there: five
  commands in a fixed order, each against the same command of the Linux build; for `gen`
  the token ids, the draft counts and the state checksum must be the Linux build's
  ([machines/mbp2019.md](machines/mbp2019.md#on-the-macbook)).
- What the kernel answers to `hw.memsize`: only the stand-in has answered it.
  `./q4asm-macos env` must print `memory:    8192 MiB` ([D90](decisions.md#d90)).
- What the kernel's sources cannot say: whether the system accepts an unsigned static
  executable, and whether the disk is marked solid-state, which sets the cluster of the
  read-ahead ([machines/mbp2019.md](machines/mbp2019.md#what-is-verified)).

Measurements:

- Which Q8_0 kernel a processor with AVX2 and without VNNI should get: the program gives
  it the AVX2 kernel, which on the laptop needs 11% to 24% more cycles than the AVX
  kernel in a prompt batch. `Q4ASM_ISA=avx` runs the other choice
  ([machines/mbp2019.md](machines/mbp2019.md#not-done), [D87](decisions.md#d87)).

Documents:

- The processor and its instruction sets are inferred from a photograph of the "About
  This Mac" window; `q4asm-macos env` prints them
  ([machines/mbp2019.md](machines/mbp2019.md#the-machine)).

### Needs an ARM machine

Checks:

- The port has run in an emulator only. On an AArch64 machine `make check-a64` runs it
  against the recorded checksums ([arm64.md](arm64.md#what-has-been-checked)).
- A missing `ldar` or `stlr` in the port's thread pool cannot show under emulation;
  T-POOL on an ARM processor is its check
  ([arm64.md](arm64.md#what-has-been-checked)).

### Needs the model

The laptop holds the model files, so these can be done there; a check that generates text
takes the machine while it runs
([machines/laptop.md](machines/laptop.md#what-is-verified)).

Defects:

- With `-q` the section timers of the timer line are wrong. No fix is on record, and no
  check computes anything with `-q` ([D14](decisions.md#d14)).
- The jobs of the draft block are booked to the timer section "rest", so "section minus
  jobs" is not serial time there ([D26](decisions.md#d26)).
- By reading: a tool name of 256 to 511 bytes is taken into the table of the tool
  grammar, but the reader's buffer for a name holds 255 bytes, so a call of such a tool
  cannot be written (`tg_build` in [`src/chat.s`](../src/chat.s), `tg_feed` in
  [`src/gen.s`](../src/gen.s)).
- By reading: `q4g -k` writes a file of kept conversations whose header says 8
  checkpoints; the `serve -k` of this build asks for 16. Not tried since the merge
  ([machines/laptop.md](machines/laptop.md#not-done), `write_keep` in
  [`gpu/q4g.c`](../gpu/q4g.c)).

Robustness:

- A slow client holds its connection for up to 30 s per read (second review, L7;
  [D15](decisions.md#d15)).
- By reading: a header that does not end within 16 MiB closes the connection without a
  status, and an error of `accept` that lasts sends the loop back to `accept` at once
  ([`src/http.s`](../src/http.s)).
- By reading: `temperature`, `top_p`, `min_p` and `top_k` are taken as they are sent,
  with no status 400 for a value that makes no sense, and `max_tokens` of 0 or less
  means no limit ([`src/chat.s`](../src/chat.s)).
- By reading: a tool list that does not fit the table of the tool grammar (256 tools,
  2,048 parameters) switches the grammar off, and nothing tells the client;
  [usage.md](usage.md#limits) does not state these limits (`tg_build` in
  [`src/chat.s`](../src/chat.s)).
- By reading: the text of a tool call beyond 1 MiB is left out without a word, and the
  call is cut inside (`take_token` in [`src/chat.s`](../src/chat.s)).
- By reading: a request nested deeper than 64 levels is answered as "not a valid JSON
  object"; the limit is not in [usage.md](usage.md#limits) (`js_valid` in
  [`src/json.s`](../src/json.s)).
- By reading: with `-L` a directory name of 400 bytes or more saves nothing and says
  nothing, and two requests of the same millisecond get one name (`req_save` in
  [`src/chat.s`](../src/chat.s)).
- By reading: a write of a `-L` file that fails ends the file where it is, without a
  message (`req_file` in [`src/chat.s`](../src/chat.s), [D90](decisions.md#d90)).
- The file of kept conversations takes its name without a sync: after a power cut the
  system decides how much of the last writing exists ([D30](decisions.md#d30)).
- By reading: of a file of kept conversations the header, the count and the lengths are
  checked; the ids, the checkpoint tables and the states are taken as they are
  (`keep_read` in [`src/gen.s`](../src/gen.s)).
- A NaN in activations, state or logits is not reported (M4 review, F7,
  [the record below](#reviews-and-deviations-the-record)); what the engine should do
  with one is not decided.

Engine code:

- `n`, several choices for one request: not implemented ([usage.md](usage.md#limits)).
- `logprobs`: not implemented ([usage.md](usage.md#limits)).
- `response_format` of type `json_schema`: the schema is not enforced, the answer is one
  JSON object ([D33](decisions.md#d33)).
- The values of a tool call are checked for their JSON type, not against the whole
  schema as llama.cpp does ([D37](decisions.md#d37)).
- A server option that turns reasoning on for requests that say nothing
  ([D83](decisions.md#d83)).
- `preserve_thinking` is not read ([D83](decisions.md#d83)).
- A count of the reasoning's tokens in the usage ([D83](decisions.md#d83)).
- Difference from the chat template: numbers are copied as the client wrote them
  ([D11](decisions.md#d11)).
- Difference from the chat template: roles, part types and tool-call ids are compared
  as written, without decoding escapes ([D11](decisions.md#d11)).
- Difference from the chat template: more than 64 tool results in a row are ordered in
  groups of 64, and with more than 256 calls in a message the results stay as sent
  ([D11](decisions.md#d11)).
- By reading: a message whose role is not `user`, `assistant` or `tool` is written as
  `system`, wherever it stands; D11 does not name it ([`src/chat.s`](../src/chat.s)).
- By reading: a request without `seed` draws from a random state that starts from the
  same constant at every start of the server, in both fibers, so sampled answers repeat
  after a restart (`rng` in [`src/gen.s`](../src/gen.s)).
- By reading: every completion has the id `chatcmpl-q4asm`, and `/v1/models` gives
  `created` 0 ([`src/chat.s`](../src/chat.s), [`src/http.s`](../src/http.s)).
- The list of earlier answers that copy drafts are taken from is not written to the
  file of `-k`: a server that starts has none ([D32](decisions.md#d32)).
- The first new session after a start has no pinned checkpoint yet
  ([D50](decisions.md#d50)).
- The rows of the lookup tables for the next token, read while the pass still runs: not
  built. Without `-P` a row can wait for the disk ([D54](decisions.md#d54)).
- The methods of [D68](decisions.md#d68) to [D76](decisions.md#d76) in the 256-bit
  kernels of `src/kfile.inc`: machines with AVX2 or AVX-VNNI run the methods of
  2026-12-10. T-KFILE checks the bits without the model; the gain has to be measured
  ([hardware.md](hardware.md#running-it-on-another-machine),
  [machines/laptop.md](machines/laptop.md#not-done)).
- Checkpoints and kept prompt ends are fixed numbers (16 and 6), kept conversations a choice
  since `-c` ([D93](decisions.md#d93)):
  a machine with little memory keeps more state than it would choose
  ([D87](decisions.md#d87), [hardware.md](hardware.md#running-it-on-another-machine)).
- A prompt batch is 128 tokens on every machine. The laptop's branch ran 256, and a
  machine that needs many seconds for a batch answers a second connection that late;
  other sizes were not tried ([machines/laptop.md](machines/laptop.md#not-done),
  [machines/mbp2019.md](machines/mbp2019.md#not-done)).

Checks:

- The build of [D90](decisions.md#d90), and that of [D91](decisions.md#d91) which passed
  with the model on the server, have not run with it on the laptop. The run that would
  close this: the logits of 48 tokens and the state of `gen` against the
  build of `84d3c8f`, T-ISA, T-CHAT, T-BATCH, T-TWO, T-SPEC and T-SRV. It waits for the
  owner's word, since the laptop cannot be used beside it.
- No check starts a server whose standard output is closed or full, nor one with `-L` and
  a directory that cannot be written; both paths were changed in
  [D90](decisions.md#d90).
- T-SRV does not pass on the laptop or through `q4asm-macemu`: its time limits are the
  server's (four cases fail on them on the laptop, with the client's timeout raised). So
  `make check` as a whole has not passed there
  ([machines/laptop.md](machines/laptop.md#what-is-verified),
  [machines/mbp2019.md](machines/mbp2019.md#what-is-verified)).
- T-CHAT, T-SPEC and the whole of T-SRV through `q4asm-macemu`
  ([machines/mbp2019.md](machines/mbp2019.md#what-is-verified)).
- T-LIST, T-DEQUANT and T-LINEAR on the model's own files are run by hand; `make
  check-nomodel`, and so `make check`, runs them on files the tests write
  ([testing.md](testing.md#the-suite)).
- LoRA adapters on the model: no check runs `fwd`, `gen` or `serve` with one, and no
  measurement of the commit that brought them, `d279755`, is on record
  ([usage.md](usage.md#options-before-the-command-in-this-order),
  [D89](decisions.md#d89)).
- Sampled, not greedy, generation with drafts against without: compared by hand once
  ([D13](decisions.md#d13)).
- The answer after a restore from a checkpoint beyond 2,051 tokens: T-SRV asserts how
  many tokens came from the cache, not the answer
  ([`tests/serve_check.py`](../tests/serve_check.py)).
- The limits on the size of an answer have no test (`OUT_MAX`, 8 MiB, in
  [`src/chat.s`](../src/chat.s)).
- A character split across two stream chunks is not made by construction; T-SRV
  compares a stream with one document for Turkish text and for an answer in which the
  model breaks a character ([D31](decisions.md#d31)).
- Not sent over HTTP by any check: more than four stop strings, or one of 256 bytes. Of
  an error only the status is compared, not the body
  ([`tests/serve_check.py`](../tests/serve_check.py)).
- `top_p`, `min_p` and `max_completion_tokens` are sent by no check, `top_k` by one
  ([`tests/serve_check.py`](../tests/serve_check.py)).
- The routes without `/v1`, `GET /models` and `POST /chat/completions`, are in no check
  and not in [usage.md](usage.md#server).
- Two requests at a time are tested with plain text only: none carries tools,
  `response_format`, reasoning or stop strings
  ([`tests/serve_check.py`](../tests/serve_check.py)).
- No check fills the queue of eight waiting requests ([usage.md](usage.md#limits),
  `PQ_N` in [`src/http.s`](../src/http.s)).
- No check gives `-M` or `-F` a file that does not fit ([usage.md](usage.md#options-before-the-command-in-this-order)).
- SIGINT is in no saved check; the checks end the server with SIGTERM. It was tried by
  hand ([machines/mbp2019.md](machines/mbp2019.md#what-is-verified)).
- T-SRV judges some cases by what the model answers, so another model file can fail
  them ([testing.md](testing.md#what-is-not-covered)).
- A key `q4asm.gain.cal` in the main model files has no test: it would need a copy of
  the model ([D85](decisions.md#d85)).
- `bench-mv` is in no check ([usage.md](usage.md#other-commands)).

Measurements:

- The regular build has no timer for generation outside the passes (the draft steps,
  the sampler, `mtp_fill`: 13% of it); what was measured there needed a build of its own
  ([D62](decisions.md#d62), [D63](decisions.md#d63)).
- `bench-mv -b N` lays its activations side by side, not as a prompt does, and cannot
  stand for a prompt batch ([D59](decisions.md#d59)).
- The tables and thresholds of `-s gain` and `-s auto` were set on the server; none are
  made for the laptop or the MacBook ([D84](decisions.md#d84)).
- Prompt batches on the laptop with nothing else running, and tokens per second against
  the branch's 89 ([machines/laptop.md](machines/laptop.md#not-done)).
- Whether 12 threads is the best number on the laptop, and where the main thread should
  run ([machines/laptop.md](machines/laptop.md#not-done)).
- Transparent huge pages are `always` on the laptop, so the private copy gets them; the
  effect is not measured ([machines/laptop.md](machines/laptop.md#the-machine)).

### Needs a decision

No entry plans these: wishes, defects whose correction is not chosen, and what no machine
of the project can show.

Defects:

- In both builds a row of F16 values whose length is no multiple of 8, or of BF16 values
  no multiple of 4, loses its last values in a product. The model has no such row; no
  correction is chosen ([arm64.md](arm64.md#what-has-been-checked)).
- Where the quantizer of an activation writes -128 (a NaN, an infinity, a block with
  nothing above about 4e-37), the Q8_0 kernel of `src/qdot.s` forms a product of the
  wrong sign, and `vpdpbusd` and the port form another. The model does not meet it; no
  correction is chosen ([arm64.md](arm64.md#how-the-port-is-written),
  [usage.md](usage.md#the-machine)).

Robustness:

- A metadata key that the model file does not have is not checked. Where llama.cpp fills
  such a key with a default, the two programs could compute with different numbers and
  nothing would report it. Whether a missing key should stop the program is not decided
  ([D90](decisions.md#d90)).
- Another quantization of the same model: what the engine accepts of it is neither
  stated nor tested; [usage.md](usage.md) names one file.
- By reading: the form of the weights is chosen by the total memory, not by what is free
  or what a control group allows, and the memory for caches and state is not checked
  against it (`env_policy` in [`src/zenv.s`](../src/zenv.s)).
- The macOS build uses the system calls of one release, 10.14.6, and does not ask which
  release it runs on
  ([machines/mbp2019.md](machines/mbp2019.md#what-follows-from-the-system)).
- On a system with more than 256 possible cpus the cpus are not found and threads are
  not pinned; no machine of the project is one ([usage.md](usage.md#the-machine)).
- On a processor without CPUID leaf 0xB every hardware thread counts as a core
  ([usage.md](usage.md#the-machine)).

Engine code:

- More than two requests at a time ([M9](#m9), [D88](decisions.md#d88)).
- Image, audio and video parts of a message are left out ([D11](decisions.md#d11)).
- A cheaper output layer for the verifying pass, which [D12](decisions.md#d12) names
  beside speculative decoding; it exists for the drafts only.
- Request fields that change nothing and give no error, `frequency_penalty`,
  `presence_penalty`, `logit_bias` and `user` among them; `model` is not compared
  ([usage.md](usage.md#server)).
- By reading: an `OPTIONS` request gets 404, so the preflight of a browser fails. The
  answers in one document carry `Access-Control-Allow-Origin: *`; a stream does not
  (`h_hdr` in [`src/http.s`](../src/http.s), the header of a stream in
  [`src/chat.s`](../src/chat.s)).
- No chunked request body (411 without `Content-Length`), no answer to
  `Expect: 100-continue`, one request per connection ([usage.md](usage.md#limits),
  [`src/http.s`](../src/http.s)).
- The sampler takes at most 256 candidates: `top_k` of 0, which switches the limit off
  in llama.cpp, means 256 (`smp_top_k` in [`src/gen.s`](../src/gen.s)).
- The file of kept conversations is written whole whenever a chat request ran since the last
  writing: about 24 KB a token and up to 1.1 GB for each conversation, 21 GB for five at the
  limit ([D30](decisions.md#d30), [D93](decisions.md#d93)).
- More than two memory nodes: the nodes after the first share the second half of the
  threads and of every matrix ([hardware.md](hardware.md#running-it-on-another-machine)).
- 512-bit kernels for AVX-512 with VNNI: none are written
  ([hardware.md](hardware.md#running-it-on-another-machine)).
- The GPU program: the engine neither starts `q4g` nor chooses it
  ([machines/laptop.md](machines/laptop.md#the-gpu-program), [D87](decisions.md#d87)).
- The GPU program processes prompts only (one token a pass runs at 5 tokens/s) and has
  no check ([machines/laptop.md](machines/laptop.md#the-gpu-program)).
- `context_length` and `general.sampling.*` of the model file are neither read nor
  checked: the limit of the context and the sampling defaults are constants of the engine
  ([D90](decisions.md#d90)).

Checks:

- Whether `make check` runs `make check-a64` where the cross tools are
  ([testing.md](testing.md#the-suite)).
- No continuous check in the public repository: nothing runs on a push
  ([D23](decisions.md#d23)).
- On the laptop the tools of `make check-a64` and of the checks that need no model are
  not installed in the system (the cross binutils, `qemu-aarch64-static`, NumPy,
  gguf-py); the runs of 2026-12-24 and 2026-12-25 used copies outside it
  ([machines/laptop.md](machines/laptop.md#what-is-verified)).

Documents:

- The draft block the service runs cannot be made again from the repository: its
  weights, the program and the requests of its training and the copy of the engine that
  wrote the residuals are outside it ([D85](decisions.md#d85),
  [machines/dl360p.md](machines/dl360p.md#where-things-are)).

### Any machine, without the model

Checked by the tests that write their own files (`make check-nomodel` runs those of the
x86 engine, `make check-a64` those of the port), or by reading. A change to a file of
`src/` that is linked before the kernels has to keep the code placement
([agent-engineering.md](agent-engineering.md#environment)).

Robustness:

- A model file made to collide in the tokenizer's hash tables can still make the
  loading slow; it cannot make the program write outside its memory
  ([D80](decisions.md#d80)).
- A long piece of text without a break is tokenized 3 to 5 times slower since
  [D90](decisions.md#d90), which merges it as one: 16 MiB, the limit of a request, took 85
  and 123 s where it took 18 and 32. It also maps 9 bytes for each of its bytes, and when
  the system refuses them the program ends, the server too. A faster merge or a limit on
  such a piece is not chosen.
- The numbers that commands take (`gen <n>`, `dequant <max>`, `test-lookup <row>` and
  others) are still read up to the first character that is no digit. By reading:
  `bench-mv <tensor> 0` does not end ([`src/main.s`](../src/main.s)).
- `tokenizer.ggml.model` and `tokenizer.ggml.pre` are not compared with what
  [`src/tok.s`](../src/tok.s) assumes ([D90](decisions.md#d90)).
- `hp_check` knows a key by a hash of 32 bits. A foreign key with the hash of one of the 38
  is taken for it, and the file is refused with a message that names the foreign key;
  `general.note_ff9v7y` is such a key ([`src/zhparam.s`](../src/zhparam.s)).
- By reading: the GGUF reader of the GPU program moves through the file without a look
  at its end, and the results of its writes are not read
  ([`gpu/q4g.c`](../gpu/q4g.c)).

Engine code:

- The binary cannot say which build it is: no version or commit in its output. The
  records name builds by commit, and [D87](decisions.md#d87) could not tell which link
  order the server's builds had.

Checks:

- T-PLACE does not see data that moves inside one file, the inside of `src/main.s` and of
  the `z*.s` files without kernels, or code that moves between two symbols of a file
  without kernels. Three of its records depend on
  how `objdump` reads constants as instructions, and an order of the link that is neither
  that of `en_US.UTF-8` nor that of `C` fails without being named
  ([`tests/place_check.py`](../tests/place_check.py), [D90](decisions.md#d90)).
- T-MACHO lets six faults pass that were put into copies of the file: another processor
  subtype, a size of the commands 8 too large, a byte behind the commands, a renamed
  segment, version 10.14.7 and a header without flags. Of the registers at the start it
  looks at `rip` only ([`tests/macho_check.py`](../tests/macho_check.py)).
- T-ARGS does not look at what an option stores, but for the limits of `-t` and `-b`, and
  has no number whose multiplication wraps
  ([`tests/args_check.py`](../tests/args_check.py)).
- T-IO without `strace` leaves out the interrupted write and passes. A standard output in
  non-blocking mode that is full ends the run with the message; it is not waited for
  ([`tests/io_check.py`](../tests/io_check.py), [`src/zzio.s`](../src/zzio.s)).
- T-ABS does not find a constant of the same file in code that follows data with no
  named label between ([`tests/abs_check.py`](../tests/abs_check.py)).
- 35 of the 38 values of `hp_check` are written a second time in
  [`src/zhparam.s`](../src/zhparam.s); a change of [`src/model.s`](../src/model.s) alone is
  seen by no check without the model.
- `tokenize` takes its text as an argument, at most 131,071 bytes. So no saved check
  reaches two long pieces in one text, a mapping that is refused or not given back, or a
  piece of 4 GiB ([D90](decisions.md#d90)).
- Nothing reports a change of size in the code of [`src/macos.s`](../src/macos.s) above
  `os_end0`, which moves what lies behind it in the macOS builds.
- The thread pool of `src/thread.s` has no check of its own: T-POOL is the port's, and
  T-LINEAR passes when no worker computes anything
  ([arm64.md](arm64.md#what-has-been-checked)).
- No saved check runs a product of several segments, in either build; the experts'
  products have many ([arm64.md](arm64.md#what-has-been-checked)).
- Not in a saved check: `act_q8` and `act_q8k` for a block of zeros, a NaN, an
  infinity, saturation and the order of the maximum. It needs a command that reads an
  activation from a file, in both builds ([arm64.md](arm64.md#what-has-been-checked)).
- Not in a saved check: rows of more than 1,024 elements
  ([arm64.md](arm64.md#what-has-been-checked)).
- No saved check gives `expf`, `vexp8` or the functions of T-MATH a NaN or an infinity
  ([arm64.md](arm64.md#what-has-been-checked)).
- The terms of the series that lie below single precision cannot be told apart by any
  value; the evidence is that the lines of the two builds read the same
  ([arm64.md](arm64.md#what-has-been-checked)).
- T-LORA has no recorded checksum: alone on an AArch64 machine a fused multiply-add
  outside the dot product passes it ([arm64.md](arm64.md#what-has-been-checked)).
- T-LORA's base matrices are F32; adapters on quantized matrices are in no saved check
  ([arm64.md](arm64.md#what-has-been-checked)).
- T-TOKFILE: 16 faults put into the tokenizer are seen by no saved check (13 lookups
  that compare only some bytes of a key, three bounds), and three narrower ones pass
  ([arm64.md](arm64.md#what-has-been-checked), "Not checked").
- The limits of the tokenizer are not checked: a vocabulary of the model's size or of
  exactly 524,288 tokens and merges, merges past the byte pool, a text that fills the
  1,048,576 ids ([arm64.md](arm64.md#what-has-been-checked)).
- A text that ends inside a sequence or a contraction with no zero byte after it:
  `tokenize` cannot make one ([arm64.md](arm64.md#what-has-been-checked)).
- The five texts of T-TOKFILE that are no UTF-8 have no independent reference: they are
  held to the checksum of the x86 engine's own ids
  ([arm64.md](arm64.md#what-has-been-checked)).
- Six of the faults that fail T-TOKFILE do so by not finishing within its time limit;
  how many depends on the load of the machine
  ([arm64.md](arm64.md#what-has-been-checked)).
- What the port's reviews ran from programs of their own is not saved: 92,312 arguments
  of the exponential, 2,000 products of several segments, about 15,000 adapters and
  command lines, about 65,700 runs of the tokenizer
  ([arm64.md](arm64.md#what-has-been-checked)).
- For the port, T-ARGS is not run, and the nine incomplete or invalid `--lora` command
  lines were compared by hand: neither is part of `make check-a64`
  ([arm64.md](arm64.md#what-has-been-checked)).
- The sampler has no test against llama.cpp's and none against an independent oracle:
  only greedy choices are compared. A command that samples from a file of logits could
  be checked against NumPy without the model
  ([testing.md](testing.md#what-is-not-covered)).
- The JSON reader, the chat template, the reader of tool calls and the grammars have no
  check without the model files: `render` and `toolcall` load the model
  ([`src/main.s`](../src/main.s), [`tests/chat_check.py`](../tests/chat_check.py)).
- Of what `src/zenv.s` finds and chooses, the checks compare three lines of `q4asm env`:
  `processor`, `kernels` and `memory`. T-ARGS asks that the lines of weights, nodes,
  threads and cpus are there and that the count of threads is one from 1 to 48, not that
  they are right ([`tests/isa_check.py`](../tests/isa_check.py),
  [`tests/macenv_check.py`](../tests/macenv_check.py)).
- The scripts `draft_ids.py`, `ids_text.py`, `replay.py` and `figures.py` of `tools/`
  have no checks ([agent-engineering.md](agent-engineering.md#code-map) says what each
  does).
- [`tests/gen_unitab.py`](../tests/gen_unitab.py) is a stub of two lines: the generator
  of [`src/unitab.inc`](../src/unitab.inc) (Unicode 16.0.0) is not in the repository.

Documents:

- R3: `alloc` and `gguf_load` name no clobbered registers. A scan of the comments above
  the exported labels of `src/` finds about 60 without the word "clobbers" or "keeps",
  these two among them; they were not read one by one ([standards.md](standards.md#r3)).
- A comment at `_start` in [`src/main.s`](../src/main.s) still calls 24 threads "one per
  core of this server"; the value is always overwritten by the `-t` of `src/zenv.s`.
- [SPEC.md](../SPEC.md), section 14, reads as before the engine existed: point 12 says
  that nothing was checked by running the model, which T-FWD* did since, and point 9
  counts LoRA adapters among the paths that are off. The adapters of `src/lora.s` have no
  section for their mathematics.
- [machines/dl360p.md](machines/dl360p.md#constants-chosen-on-this-machine) still places
  the processor map in `pin_self` and the default of 24 threads in `src/main.s`; since
  [D87](decisions.md#d87) both come from `src/zenv.s`. Its rule to push "`main`, then
  this branch" names a branch that is deleted ([D89](decisions.md#d89)).

### The AArch64 port

An AArch64 port was begun on 2026-12-24 (`a64/`). Its milestones A1 to A8 and their state
are in [arm64.md](arm64.md#milestones), not in the table at the top. Done, under
emulation: A1 (the GGUF reader, `list`), A2 (dequantization, `expf`), A3 (the vector
functions, the thread pool, products through the float kernel, adapters), of A4 the
integer kernels for rows in the form of the model file, and A5 (the tokenizer). Open:

- A4 (b): the private forms that `model_localize` writes and their kernels, and with
  them the comparison of placed Q8_0 rows with the x86 engine and the split of a whole
  matrix between the two halves of the threads, which the port's test commands do not
  make. It needs `model_localize` (A6).
- A6: the forward pass, `model.s`, with `hp_check` and the 107 files of T-GGUF that need
  `fwd`: two of tensor shapes and 105 of metadata ([D90](decisions.md#d90)).
  Its checks need the model and llama.cpp's dumps: the server, under emulation.
- A7: generation, drafts, two requests at a time.
- A8: JSON, chat, the server, and the options and commands of `src/main.s` the port
  does not read yet.
- The port reads `-t` and `-b` in that order only and takes a number up to its first
  character that is no digit; the x86 engine does neither since [D90](decisions.md#d90)
  ([`a64/main.s`](../a64/main.s)).
- Choices that are open: how many threads and how they are pinned, what
  `model_localize` copies, the timers. `src/zenv.s` has no counterpart in the port, and
  no milestone names it.

## Reviews and deviations: the record

What the reviews found and what was done about it. What is still open of it is in the
list above and only named here.

- From the independent review of M4 (2026-12-07): the checker now fails on missing
  records (F1); `ple_conv` is compared and a 17-token run covers the PLE history (F2), the
  17-token run is not yet a make target ([Open](#needs-the-server)). F3:
  [D6](decisions.md#d6) gives as the cause that llama.cpp quantizes activations where
  q4asm's reference path multiplied in f32. The review found that too narrow: llama.cpp's
  own difference between batch sizes enters in its expert products. D6 is left as it was
  written, since an entry records what was said then, so this line is the correction; the
  review's own text is not kept under `docs/reviews/`. How the two programs differ now
  that both quantize activations is in
  [testing.md](testing.md#what-the-same-as-llamacpp-can-mean). F5 (R4):
  tensor shapes are checked against the file since [D80](decisions.md#d80), with two
  files of T-GGUF, and the hyperparameters and the PLE and rope constants against its
  metadata since [D90](decisions.md#d90). F7: NaN is not reported
  ([Open](#needs-the-model)).
- Second independent review (2026-12-07, server, generation, threads, tokenizer, kernels):
  - Fixed, with tests: writes past the prompt buffer (H1, [D15](decisions.md#d15)); forged
    special tokens and a crash on a token id outside the vocabulary (H2); raw indexer keys
    damaged by rejected drafts beyond 2051 tokens (M1, [D16](decisions.md#d16)); a client
    that left or stopped reading held the server (M2); array and null argument values in
    the history (M3); parameter values that only looked like numbers sent as raw JSON
    (M4, [D11](decisions.md#d11)); reading past the end of a cut `\u` escape (M5); BPE
    merging one pass per merge (M6: now one pass per rank, and tokenizing stops at the
    context size); `-s` above 3 (L1); exponents of numbers (L2); the same prompt again
    reprocessed up to 255 tokens (L3); answer buffers without an end (L4); a non-stream
    answer cut inside a character (L5); `Content-Length` matched inside other header
    names (L6); a closed stderr ended the server (L8); stale comments (L9).
  - Found by the new tests, fixed: an empty `messages`, `tools` or `tool_calls` array
    crashed the server (`js_first` returned a character); a body cut in the middle was
    answered as if it were complete (bodies are validated now); tool definitions were copied
    with the client's escapes instead of llama.cpp's spelling; tool results were not put
    into the order of their calls.
  - Left open then: a slow client holds the one connection for up to 30 s per read (L7,
    [Open](#needs-the-model)); pieces of more than 65536 bytes, which are
    merged as one since [D90](decisions.md#d90).
- Review of these changes (2026-12-07, a second reviewer): fixed, a token handed out
  without being processed when the client left during a plain step, with stale logits
  for the same prompt afterwards; quoted text for a parameter that allows no string;
  `enum` and `const` as the source of a parameter's types; tool results placed with one
  scan of the calls per assistant message instead of one per result; bytes behind the
  request hid a closed connection; the body now ends at `Content-Length`; white space
  trimmed as C defines it; the seed read as an integer. Tests made sharper where the
  review showed they could pass with the behaviour broken (special-token marker with a
  valid id, clients that leave, the token count of the long prompt). Left as documented
  differences: [D11](decisions.md#d11); the three of them are in the list above.
- The lossy option `-q` has its quality measurement since 2026-12-08: at 4 bits
  generation with drafts is 11% faster and the perplexity 4 to 13% higher; the option
  stays off ([D14](decisions.md#d14)).
- `chat.s` was produced once from a text with shorthand for string literals
  (`build/gen/chat.in`); `chat.s` is the source now.
- `softplusf`, `sincos` and the other functions of `src/math2.s` and `src/vec.s` have a unit
  check against an oracle since 2026-12-24: T-MATH (`q4asm test-math`, `make check-math`).
- Deviations from the rules at adoption:
  - R3: `alloc`, `write_all`, `gguf_load`, `linear` and `linear_at` had no clobber list
    and `exit_ok` no comment. `linear`, `linear_at` and, since [D90](decisions.md#d90),
    `write_all` state theirs now, and `exit_ok` has a comment; the others are in the list
    above.
  - R4: `linear_at` did not check the row length against its buffer, the tensor type, or
    the block multiple, and the GGUF reader did not check the file bounds. Since
    [D80](decisions.md#d80) the reader checks every length, count and offset against the
    end of the file, the type of a tensor and that its data is whole blocks in a row
    (T-GGUF). A row longer than 8,192 elements stops the program where a product is set
    up (`mv_begin` in `src/blas.s`). The third deviation, write errors of buffered
    output, is corrected since [D90](decisions.md#d90): the program ends with a message
    (T-IO).
- The alignment of `iq4nl_tab` was flagged by reading. Since 2026-12-24 T-DEQUANT and
  T-LINEAR on files the tests write run the aligned load that reads the table
  (`dq_iq4_nl` in `src/dequant.s`), which faults on a table that is not aligned. (`expf`
  near its upper clamp, about 88.38, is tested since 2026-12-24: T-EXP runs to 90.)
- Performance findings PERF-001 to PERF-004 of the
  [first performance review](reviews/perf-review-2026-12-07.md) were left for M7 and are
  done: kernels that read the quantized rows and a private copy placed by memory node
  ([D8](decisions.md#d8)), threads and row jobs ([D9](decisions.md#d9)), read-ahead
  where rows come from the file ([D54](decisions.md#d54), [D87](decisions.md#d87)), and
  the section timers with the command `bench-mv`. The review's own text still calls them
  open; it is kept as it was written.
