# Plan

Owner of milestones and open items. Mathematics: [SPEC.md](../SPEC.md).

| ID | Milestone | Done when | State (2026-12-07) |
|---|---|---|---|
| M1 | GGUF reader | T-LIST passes | Done |
| M2 | Dequantizers for all eight tensor formats | T-DEQUANT passes | Done |
| M3 | Core kernels | T-LINEAR and T-EXP pass from saved checkers | Kernels written; both have saved checkers since 2026-12-24 (`make check-exp`; `make check-linear`, on matrices the test writes, the types of the float kernel) |
| M4 | Forward pass for one token and for a batch, with state | Intermediate tensors and logits match llama.cpp within the recorded bounds | Done with the recorded deviation, accepted on 2026-12-08; batched, integer kernels, threads; independent review of the first version done 2026-12-07, findings handled or listed below |
| M5 | Tokenizer, sampler, generation, chat endpoint | Text in, text out over HTTP | Done: T-TOK, T-CHAT and T-SRV pass; `q4asm serve` answers chat requests, streams, calls tools, reuses the cached prefix. Independent review 2026-12-07, findings handled or listed below |
| M6 | Same quality as llama.cpp | Agreement with llama.cpp is as good as llama.cpp's agreement with itself | Measured on 2600 tokens, see below |
| M7 | Speed (goal: about 40 tokens/s; production llama.cpp: above 20) | Measured back to back against llama.cpp | 21 tokens/s plain, 22-27 with speculative decoding; 46 on text that repeats its context; prompt 65 tokens/s; back to back 1.4-2.0 times the production llama.cpp server; the ceiling of the memory bus for new text is about 41. See "Speed", [D12](decisions.md#d12)-[D14](decisions.md#d14), [D20](decisions.md#d20) |
| M8 | Long context | Prompts beyond 2051 tokens use the block-sparse selection | Implemented (indexer, 98304 tokens); checked to 2600 tokens. Since [D82](decisions.md#d82) 131,072 tokens, checked with a conversation of 111,252 (T-CTX) |

Goal: [D7](decisions.md#d7).

Other machines ([D87](decisions.md#d87), 2026-12-24): one branch and one build, which finds
the machine when it starts. Verified on the laptop (Core Ultra 5 225H): T-ISA and the
checks that need no llama.cpp tree, state in
[machines/laptop.md](machines/laptop.md#what-is-verified). Open: `make check` on the
server with this build (T-TOK and T-FWD need its llama.cpp tree) and a measurement there
against the build that was measured last, `74a29ad` ([D89](decisions.md#d89): the commit
after it moved the kernels, and since D89 the code behind `src/main.s` lies a page further);
the first run on the MacBook (T-MAC); the kernels of D68 to D76 for AVX2.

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

Where a token's time goes now (millions of cycles, about 147 in total): hyper-connection
mixers 21, linear attention 50, full attention 12, feed-forward 40-46, output layer 15.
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

Where the goal of about 40 tokens/s stands: passed on text that repeats its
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
prose up to 3%; a later target of 45 tokens/s on code and 40 on Turkish over HTTP is not
reached (40.9 and 31.2 on eight fixed prompts).

Next: nothing measured is left. The four remaining items were tried on 2026-12-08
([D21](decisions.md#d21)); one was adopted. Ideas without a measurement behind them
followed ([D22](decisions.md#d22)): the layout of the pool's words and prefetching by idle
threads gave 3-4%, a fixed share of the rows for small products another 1-2%, fetches
aligned with those shares, an uneven split of small matrices and shares in eight parts
another 0.2-1%. The last item of that list, the work of one token inside the product
jobs, was measured instead of built: see the end of [D22](decisions.md#d22) for what the
main thread's 11% of a pass consists of. Through the server after these steps
(2026-12-08, `tests/bench_requests.py`, two runs): generation 47.8-48.1, 28.5 and
23.8-23.9 tokens/s; prompts 57-68 tokens/s. Two more of the same kind followed: the K
kernels ask for their weights ahead (1.3-1.7%), and the last state of a batch is written
past the caches (1.2% plain, 0.2% with drafts). After them: 48.3-48.9, 28.9-29.2 and
24.2-24.3 tokens/s.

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

Limits of M4: context up to 2048 tokens (dense causal attention, SPEC.md 9.3; the indexer
keys are not stored, so longer contexts stop with an error); block 40 (MTP) is not run.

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

Open after it: a pass for a prompt batch and the other request's token together (the
batch layout allows it, the big-batch rule of the state sets is still one flag for the
whole batch); the passes of the MTP block of two requests are not merged; more than two
requests at a time.

## Open items

- From the independent review of M4 (2026-12-07): the checker now fails on missing
  records (F1); `ple_conv` is compared and a 17-token run covers the PLE history (F2), the
  17-token run is not yet a make target; D6's cause statement is too narrow: llama.cpp's
  own difference between batch sizes enters in its expert products (F3); tensor shapes and
  the PLE / rope constants are not checked against the file (F5, R4); NaN is not reported
  (F7).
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
  - Open: a slow client holds the one connection for up to 30 s per read (L7); a piece of
    more than 65536 bytes without a break is tokenized in parts of that length.
- Review of these changes (2026-12-07, a second reviewer): fixed, a token handed out
  without being processed when the client left during a plain step, with stale logits
  for the same prompt afterwards; quoted text for a parameter that allows no string;
  `enum` and `const` as the source of a parameter's types; tool results placed with one
  scan of the calls per assistant message instead of one per result; bytes behind the
  request hid a closed connection; the body now ends at `Content-Length`; white space
  trimmed as C defines it; the seed read as an integer. Tests made sharper where the
  review showed they could pass with the behaviour broken (special-token marker with a
  valid id, clients that leave, the token count of the long prompt). Left as documented
  differences: [D11](decisions.md#d11).
- Not covered by a test: sampled (not greedy) generation with drafts against without
  (compared by hand once), checkpoint restore beyond 2051 tokens, the answer-size limits,
  a character split across stream chunks.
- Not implemented: `n`, `logprobs`, the schema of `response_format` and of tool-call
  values (only their JSON type is checked, [D37](decisions.md#d37)), image parts.
- The lossy option `-q` has no quality measurement; the sampler has no test against
  llama.cpp's (only greedy choices are compared); T-SRV judges some cases by what the
  model answers, so a different model file can fail them.
- Options must be given in a fixed order.
- `chat.s` was produced once from a text with shorthand for string literals
  (`build/gen/chat.in`); `chat.s` is the source now.

- `make check` does not run T-LIST, T-DEQUANT and T-LINEAR on the model's files. (Since
  2026-12-24 it runs them on files the tests write, and T-EXP.)
- An AArch64 port was begun on 2026-12-24 (`a64/`). Its milestones A1 to A8 and their
  state are in [arm64.md](arm64.md), not in the table above; A1 (the GGUF reader, `list`)
  A2 (dequantization, `expf`) and A3 (the vector functions, the thread pool, products
  through the float kernel, adapters) are done, of A4 the integer kernels for rows in
  the form of the model file, and A5 (the tokenizer).
- `softplusf`, `sincos` and the other functions of `src/math2.s` and `src/vec.s` have a unit
  check against an oracle since 2026-12-24: T-MATH (`q4asm test-math`, `make check-math`).
- Deviations from the rules at adoption:
  - R3: `alloc`, `write_all`, `gguf_load`, `linear`, `linear_at` have no clobber list;
    `exit_ok` has no comment.
  - R4: `linear_at` does not check the row length against its buffer, the tensor type, or
    the block multiple; the GGUF reader does not check the file bounds; buffered output
    ignores write errors.
- The alignment of `iq4nl_tab` was flagged by reading and is not tested. (`expf` near its
  upper clamp, about 88.38, is tested since 2026-12-24: T-EXP runs to 90.)
- Performance findings PERF-001 to PERF-004: for M7.
