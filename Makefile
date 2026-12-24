# q4asm: Qwen4 inference engine in x86-64 assembly (GNU as, Intel syntax, no libc)
SRC := $(wildcard src/*.s)
OBJ := $(SRC:src/%.s=build/%.o)
INC := $(wildcard src/*.inc)
# The entry point is env_start (src/zenv.s): it finds the machine, then goes to _start.
# The z*.s files sort last and so are linked last: no code of the files before them moves.
# The order of the others is the one $(wildcard) gives, which follows the locale of the
# shell that builds: math2.o before math.o and zk_avx2.o before zk_avx.o under en_US.UTF-8,
# after them under C.  The two orders give programs that differ in where the code of
# those four files lies and, by 16 bytes, where 110 constants lie; no other code moves.
LDFLAGS := -static -e env_start
# src/main.s lies in the middle of the link: its code and its constants are padded so
# that each grew by a whole page, and what lies behind it keeps its place within a page (D89).  A change
# of their size stops the build here; the two .skip of src/main.s are what to change.
MAIN_SIZES := 9258 5195
q4asm: $(OBJ)
	@set -- $$(size -A build/main.o | awk '$$1 == ".text" || $$1 == ".rodata" {print $$2}'); \
	 test "$$1 $$2" = "$(MAIN_SIZES)" || { echo "q4asm: code and constants of src/main.s are $$1 and $$2 bytes, not $(MAIN_SIZES): change its two .skip so that each grows by whole pages, then MAIN_SIZES (docs/agent-engineering.md, Code placement)"; exit 1; }
	ld $(LDFLAGS) -o $@ $(OBJ)
build/%.o: src/%.s $(INC)
	@mkdir -p build
	as --64 -I src -o $@ $<
# The macOS build (docs/machines/mbp2019.md): the same sources with MACOS (every system
# call goes through src/macos.s), linked as usual and turned into a static Mach-O
# executable for macOS 10.14.  Built here, on Linux; copy q4asm-macos to the Mac.
MACDEF := --defsym MACOS=1
q4asm-macos: build/mac/q4asm.elf tools/elf2macho.py
	python3 tools/elf2macho.py $< $@
build/mac/q4asm.elf: $(SRC:src/%.s=build/mac/%.o)
	ld $(LDFLAGS) -o $@ $^
build/mac/%.o: src/%.s $(INC)
	@mkdir -p build/mac
	as --64 -I src $(MACDEF) -o $@ $<
# The same build with tests/darwin_emu.s in the place of the macOS kernel: a Linux program
# that runs the macOS layer.  `make check-... Q=./q4asm-macemu` runs a check through it.
q4asm-macemu: $(SRC:src/%.s=build/macemu/%.o) build/macemu/darwin_emu.o
	ld $(LDFLAGS) -o $@ $^
build/macemu/%.o: src/%.s $(INC)
	@mkdir -p build/macemu
	as --64 -I src $(MACDEF) --defsym DARWIN_EMU=1 -o $@ $<
build/macemu/darwin_emu.o: tests/darwin_emu.s
	@mkdir -p build/macemu
	as --64 -o $@ $<
# gpu/q4g: the whole forward pass on an integrated GPU, a program of its own in C and
# OpenCL (docs/machines/laptop.md).  Not part of q4asm and not built by default; needs a
# C compiler and the OpenCL library.
q4g: build/q4g
build/q4g: gpu/q4g.c gpu/q4g.cl
	@mkdir -p build
	gcc -O2 -o $@ gpu/q4g.c -l:libOpenCL.so.1 -lm
# The program the checks run.
Q ?= ./q4asm
# Paths of the machine: W = a built llama.cpp tree that implements qwen4exp (for the
# reference tool and gguf-py), MODEL = the path of the model's split files without
# "-00001-of-00002.gguf", MTP = optionally a GGUF file with another draft block (-M).
# Give them on the command line or in local.mk, which is not
# tracked on the main branch (local.mk.example shows the form).
-include local.mk
# The AArch64 port (a64/, docs/arm64.md): the same program for an ARM server, as far as it
# is ported.  On an x86 machine it is assembled with the cross binutils
# (binutils-aarch64-linux-gnu) and run by qemu-aarch64-static (qemu-user-static); on an
# AArch64 machine with as and ld, and run as it is.  build/a64/run is what the checks start.
A64NATIVE := $(filter aarch64,$(shell uname -m))
A64AS ?= $(if $(A64NATIVE),as,aarch64-linux-gnu-as)
A64LD ?= $(if $(A64NATIVE),ld,aarch64-linux-gnu-ld)
A64RUN ?= $(if $(A64NATIVE),,qemu-aarch64-static)
A64SRC := $(wildcard a64/*.s)
A64OBJ := $(A64SRC:a64/%.s=build/a64/%.o)
q4asm-a64: $(A64OBJ)
	$(A64LD) -static -o $@ $(A64OBJ)
build/a64/%.o: a64/%.s a64/defs.inc src/unitab.inc
	@mkdir -p build/a64
	$(A64AS) -march=armv8.2-a+dotprod -I a64 -I src -o $@ $<
build/a64/run: q4asm-a64
	printf '#!/bin/sh\nexec $(A64RUN) "$(CURDIR)/q4asm-a64" "$$@"\n' > $@
	chmod +x $@
# The checks of the port, as far as it goes: T-GGUF for the files read with `list` and
# `tokenize`; T-LIST and T-DEQUANT on files written by the tests; T-EXP, T-MATH, T-LINEAR,
# T-KFILE and T-TOKFILE, where the port must also write what the x86 engine writes; T-POOL,
# the thread pool against itself; and T-LORA.  On an x86-64 machine the x86 engine is built
# and run beside the port; on an AArch64 machine it cannot be, and the checksums below
# stand for its output in T-EXP, T-MATH, T-LINEAR, T-KFILE and T-TOKFILE (of 2026-12-24:
# when src/math.s, src/math2.s, src/vec.s, the kernels, the tokenizer or the commands
# change what they write, they change too; `LINEAR_BITS=1 python3 tests/linear_check.py
# ./q4asm`, `KFILE_BITS=1 python3 tests/kfile_check.py ./q4asm` and `TOKFILE_BITS=1 python3
# tests/tokfile_check.py ./q4asm` print the last three).  T-LORA has no checksum: on an
# AArch64 machine it compares with NumPy only, and with the x86 engine's bits only where
# that engine runs.  No model needed.
A64_X86 := $(if $(A64NATIVE),,./q4asm)
A64_EXP_BITS := 2488cfb0f3935d8bc41ad6da88aacb818bf7e6a547ee6ee61c0015a851b34488
A64_MATH_BITS := d2e8ddd7e0e6f2611594658b5dece21c7761ff718d815de47183f103de0d327d
A64_LINEAR_BITS := 6613ffba47257766356c7d8c86b2ab1ab1c66e05c730cbb30fb8a1cba0c34d76
A64_KFILE_BITS := 3b9c3fd6e4d1f7abedc4ddffc578372a88ed3f97c236672dbfeee9958975c3ee
A64_TOKFILE_BITS := b436700bd4fca23425e003ac90baaa290b029a06bbdc5a8f43d06f91170b6a91
.PHONY: check-a64 check-list
check-a64: build/a64/run $(if $(A64NATIVE),,q4asm)
	python3 tests/gguf_check.py build/a64/run build/gguf-tmp-a64 list,tokenize
	python3 tests/list_check.py build/a64/run
	python3 tests/dequant_file_check.py build/a64/run
	python3 tests/exp_check.py --bits $(A64_EXP_BITS) $(A64_X86) build/a64/run
	python3 tests/math_check.py --bits $(A64_MATH_BITS) $(A64_X86) build/a64/run
	python3 tests/linear_check.py --bits $(A64_LINEAR_BITS) $(A64_X86) build/a64/run
	python3 tests/kfile_check.py --bits $(A64_KFILE_BITS) $(A64_X86) build/a64/run
	python3 tests/pool_check.py build/a64/run
	python3 tests/lora_check.py $(A64_X86) build/a64/run
	python3 tests/tokfile_check.py --bits $(A64_TOKFILE_BITS) $(A64_X86) build/a64/run
W ?=
MODEL ?=
MTP ?=
GGUF_PY ?= $(W)/gguf-py
export GGUF_PY
.PHONY: need-w need-model refs check check-gguf check-fwd check-tok check-chat check-batch check-two check-spec check-srv check-again clean
need-w:
	@test -n "$(W)" || { echo "q4asm: set W=<llama.cpp tree> on the command line or in local.mk"; exit 1; }
need-model:
	@test -n "$(MODEL)" || { echo "q4asm: set MODEL=<prefix of the split files> on the command line or in local.mk"; exit 1; }
# Reference tool on that llama.cpp build (C++, test side only).
build/ref: tests/ref.cpp | need-w
	@mkdir -p build
	g++ -O2 -std=c++17 -I$(W)/include -I$(W)/ggml/include $< -o $@ \
	    -L$(W)/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$(W)/build/bin
# Reference dumps of llama.cpp for the forward-pass checks (about two minutes).
GGUF := $(MODEL)-00001-of-00002.gguf $(MODEL)-00002-of-00002.gguf
IDS5 := 760 6511 314 9338 369
empty :=
space := $(empty) $(empty)
comma := ,
refs: build/ref need-model
	rm -rf build/ref1 build/ref5 && mkdir -p build/ref1 build/ref5
	build/ref $(firstword $(GGUF)) dump build/ref1 $(firstword $(IDS5))
	build/ref $(firstword $(GGUF)) dump build/ref5 $(IDS5)
# T-FWD1, T-FWD5, T-FWD5F (docs/plan.md, M4).  Needs `make refs` once.
check-fwd: $(Q) need-model
	rm -f build/fwd1.bin build/fwd5r.bin build/fwd5b.bin build/fwd5.bin
	$(Q) fwd build/fwd1.bin $(firstword $(IDS5)) $(GGUF)
	python3 tests/fwd_check.py build/fwd1.bin build/ref1
	python3 tests/fwd_route.py build/ref5 5 build/route5.bin
	$(Q) fwd-route build/fwd5r.bin $(subst $(space),$(comma),$(IDS5)) build/route5.bin $(GGUF)
	python3 tests/fwd_check.py build/fwd5r.bin build/ref5 --forced
	$(Q) -b 5 fwd-route build/fwd5b.bin $(subst $(space),$(comma),$(IDS5)) build/route5.bin $(GGUF)
	python3 tests/fwd_check.py build/fwd5b.bin build/ref5 --forced
	$(Q) fwd build/fwd5.bin $(subst $(space),$(comma),$(IDS5)) $(GGUF)
	python3 tests/fwd_check.py build/fwd5.bin build/ref5 --argmax-only
# T-TOK: the tokenizer against llama.cpp.
check-tok: $(Q) build/ref need-model
	python3 tests/tok_check.py $(Q) build/ref $(firstword $(GGUF))
# T-CHAT: chat template and tool-call reader (no model run).  Needs jinja2; a private copy
# goes into build/venv.
build/venv/ok:
	python3 -m venv build/venv
	build/venv/bin/pip install -q jinja2
	touch $@
check-chat: $(Q) build/venv/ok need-model
	build/venv/bin/python tests/chat_check.py $(Q) $(GGUF)
# T-BATCH: a batch computes every position exactly as a single pass does.
IDS48 := 760,6511,314,9338,369,11751,13,561,6511,314,9564,369,19241,13,561,6511,314,14898,369,21047,13,561,6511,314,17163,369,23327,13,561,220,21,20956,9197,30183,1110,1850,37705,17972,79084,81099,12102,11495,10589,36346,7613,291,2176,198
IDS100 := $(IDS48),$(IDS48),760,6511,314,9338
check-batch: $(Q) need-model
	$(Q) -b 1 -l fwd build/batch1.bin $(IDS48) $(GGUF) > /dev/null
	$(Q) -b 5 -l fwd build/batch5.bin $(IDS48) $(GGUF) > /dev/null
	$(Q) -b 16 -l fwd build/batch16.bin $(IDS48) $(GGUF) > /dev/null
	$(Q) -b 64 -l fwd build/batch48.bin $(IDS48) $(GGUF) > /dev/null
	cmp build/batch1.bin build/batch5.bin
	cmp build/batch1.bin build/batch16.bin
	cmp build/batch1.bin build/batch48.bin
	$(Q) -b 1 -l fwd build/batch1x.bin $(IDS100) $(GGUF) > /dev/null
	$(Q) -b 64 -l fwd build/batch100.bin $(IDS100) $(GGUF) > /dev/null
	cmp build/batch1x.bin build/batch100.bin
	$(Q) -b 128 -l fwd build/batch100w.bin $(IDS100) $(GGUF) > /dev/null
	cmp build/batch1x.bin build/batch100w.bin
	$(Q) -b 16 -l -P fwd build/batch16p.bin $(IDS48) $(GGUF) > /dev/null
	cmp build/batch1.bin build/batch16p.bin
	@echo "T-BATCH: logits of batches of 1, 5, 16, 48, 64 + 36 and 100 are identical, and with the lookup tables copied (-P)"
# T-SPEC: speculative decoding leaves tokens and state as plain decoding does (about 15 minutes).
check-spec: $(Q) need-model
	python3 tests/spec_check.py $(Q) $(GGUF) $(if $(MTP),-M $(MTP)) -F data/draft-ids.txt
# T-LIVE: tests/bench_live.py against itself and a stand-in for the server; needs no model.
check-live:
	python3 tests/bench_live.py selftest
.PHONY: check-live
# T-SRV: the server through HTTP, with the malformed requests.  Starts its own server.
PORT ?= 8197
check-srv: $(Q) need-model
	python3 tests/serve_run.py $(PORT) $(Q) $(GGUF)
# T-AGAIN: a request asked again (the copy from what was generated before), every draft option.
check-again: $(Q) need-model
	python3 tests/again_check.py $(PORT) $(Q) $(GGUF) $(if $(MTP),-M $(MTP)) -F data/draft-ids.txt
check-two: $(Q) need-model
	python3 tests/two_check.py $(Q) $(GGUF)
# T-GGUF: damaged and hostile model files stop the program with a message (no model needed;
# one scratch file is sparse, 11.5 GB on paper).
check-gguf: $(Q)
	python3 tests/gguf_check.py $(Q) build/gguf-tmp
# T-ARGS: command lines without a command or without the value of an option end with the
# usage text, never with a signal (no model needed).
.PHONY: check-args
check-args: $(Q)
	python3 tests/args_check.py $(Q)
# T-LIST on files written by the test: the tensor table against gguf-py's (no model needed).
check-list: $(Q)
	python3 tests/list_check.py $(Q)
# T-DEQUANT on a file written by the test (every element type, bit for bit against gguf-py)
# and T-EXP (test-exp against NumPy).  No model needed.
.PHONY: check-dequant check-exp check-math check-linear
# T-LINEAR on a file written by the test: the products of the types that go through the
# float kernel against NumPy (the others: T-KFILE).  No model needed.
check-linear: $(Q)
	python3 tests/linear_check.py $(Q)
# T-MATH: the functions of math2.s and vec.s (test-math) against NumPy.  No model needed.
check-math: $(Q)
	python3 tests/math_check.py $(Q)
check-dequant: $(Q)
	python3 tests/dequant_file_check.py $(Q)
check-exp: $(Q)
	python3 tests/exp_check.py $(Q)
# T-ISA: every choice of kernels and of the form of the weights that the processor can
# run (src/zenv.s) gives the same products: a small file with one matrix of every integer
# type against NumPy and among the choices (no model needed), then the logits of 48 tokens
# of the model, 16 a batch, with the kernels of every level and the experts in the file
# against the machine's own choice.
# The check asks the program which levels the processor has (`q4asm env`) when it runs.
check-isa: $(Q) need-model
	@mkdir -p build
	python3 tests/isa_check.py $(Q) build $(IDS48) $(GGUF)
# T-LORA: synthetic GGUF adapter checked against NumPy.
.PHONY: check-lora
check-lora: $(Q)
	python3 tests/lora_check.py $(Q)
# T-KFILE: the kernels for K rows in the file's form (src/kfile.inc, with every level the
# processor has) and for Q8_0 rows against NumPy on gguf-py weights, one activation and
# several; no model needed, gguf-py from GGUF_PY or an installed gguf package.
.PHONY: check-kfile
check-kfile: $(Q)
	python3 tests/kfile_check.py --bits $(A64_KFILE_BITS) $(Q)
# T-TOKFILE: the tokenizer on a vocabulary the test writes, against a tokenizer in Python
# (T-TOK is the check against llama.cpp on the model's vocabulary).  The texts that are no
# UTF-8 have no such reference: for them, and for all, the ids must have the checksum
# recorded above for the port.  No model needed.
.PHONY: check-tokfile
check-tokfile: $(Q)
	python3 tests/tokfile_check.py --bits $(A64_TOKFILE_BITS) $(Q)
# T-CTX: a conversation beyond 98,304 tokens, the limit before D82.  About 25 minutes, so
# not part of `make check`.  Starts its own server.
check-ctx: $(Q) need-model
	python3 tests/ctx_check.py $(PORT) $(Q) $(GGUF)
check: check-live check-args check-gguf check-list check-dequant check-exp check-math check-linear check-lora check-kfile check-tokfile check-isa check-tok check-chat check-fwd check-batch check-two check-spec check-srv check-again
clean:
	rm -rf build q4asm q4asm-macos q4asm-macemu q4asm-a64
.PHONY: clean refs check-gguf check-fwd check-tok check-chat check-batch check-two check-spec check-srv check-again check-ctx check check-isa q4g
