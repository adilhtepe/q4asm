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
# A file added before it in the link, or code added to another file, this does not see:
# check-place (T-PLACE) sees a code symbol that moved and a file whose code grew, and in
# the files with the kernels an instruction that moved (tests/place_check.py says what it
# does not see).
MAIN_SIZES := 9321 5195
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
# src/main.s has another size there (its system calls are calls), guarded as above.
MAIN_SIZES_MAC := 9330 5195
build/mac/q4asm.elf: $(SRC:src/%.s=build/mac/%.o)
	@set -- $$(size -A build/mac/main.o | awk '$$1 == ".text" || $$1 == ".rodata" {print $$2}'); \
	 test "$$1 $$2" = "$(MAIN_SIZES_MAC)" || { echo "q4asm-macos: code and constants of src/main.s are $$1 and $$2 bytes, not $(MAIN_SIZES_MAC): change its .skip under MACOS (docs/agent-engineering.md, Code placement)"; exit 1; }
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
# the thread pool against itself; T-LORA; and T-IO.  On an x86-64 machine the x86 engine is built
# and run beside the port; on an AArch64 machine it cannot be, and the checksums below
# stand for its output in T-EXP, T-MATH, T-LINEAR, T-KFILE and T-TOKFILE (of 2026-12-24).
# T-LORA has no checksum: on an AArch64 machine it compares with NumPy only, and with the
# x86 engine's bits only where that engine runs.  No model needed.
# The checksums are of what the x86 engine writes: when src/math.s, src/math2.s, src/vec.s,
# the kernels, the tokenizer or the commands change that, they change too.  Each is renewed
# by its check, run on the x86 engine without --bits and with a switch that prints the
# checksum behind the word named here; the check must pass against its own oracle, and why
# the bits changed belongs in the commit:
#   A64_EXP_BITS      EXP_BITS=1 python3 tests/exp_check.py ./q4asm           EXPBITS
#   A64_MATH_BITS     MATH_BITS=1 python3 tests/math_check.py ./q4asm         MATHBITS
#   A64_LINEAR_BITS   LINEAR_BITS=1 python3 tests/linear_check.py ./q4asm     LINEARBITS
#   A64_KFILE_BITS    KFILE_BITS=1 python3 tests/kfile_check.py ./q4asm       KFILEBITS
#   A64_TOKFILE_BITS  TOKFILE_BITS=1 python3 tests/tokfile_check.py ./q4asm   TOKFILEBITS
# check-kfile and check-tokfile hold the x86 engine to the last two; check-make (T-MAKE)
# runs the first three commands and asks for the checksums that stand here.
A64_X86 := $(if $(A64NATIVE),,./q4asm)
A64_EXP_BITS := 2488cfb0f3935d8bc41ad6da88aacb818bf7e6a547ee6ee61c0015a851b34488
A64_MATH_BITS := d2e8ddd7e0e6f2611594658b5dece21c7761ff718d815de47183f103de0d327d
A64_LINEAR_BITS := 6613ffba47257766356c7d8c86b2ab1ab1c66e05c730cbb30fb8a1cba0c34d76
A64_KFILE_BITS := 3b9c3fd6e4d1f7abedc4ddffc578372a88ed3f97c236672dbfeee9958975c3ee
A64_TOKFILE_BITS := f52e396ed51931af0cba8398fed6bf9a39147b7975e7d1833bcdc7443ddd2322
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
	python3 tests/io_check.py $(A64_X86) build/a64/run
	python3 tests/tokfile_check.py --bits $(A64_TOKFILE_BITS) $(A64_X86) build/a64/run
W ?=
MODEL ?=
MTP ?=
GGUF_PY ?= $(W)/gguf-py
export GGUF_PY
.PHONY: need-w need-model need-refs refs check check-gguf check-fwd check-tok check-chat check-batch check-two check-spec check-srv check-again clean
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
# The dumps `make refs` writes; logits.bin is the file a dump ends with.  The checks that
# read them stop here when they are missing: writing them loads the model in llama.cpp,
# which no check does by itself.
need-refs:
	@test -f build/ref1/logits.bin -a -f build/ref5/logits.bin || { echo "q4asm: the reference dumps build/ref1 and build/ref5 are missing: run 'make refs' once (it needs W and MODEL and loads the model in llama.cpp, about two minutes)"; exit 1; }
# T-FWD1, T-FWD5, T-FWD5B, T-FWD5F (docs/plan.md, M4), against the dumps of `make refs`.
check-fwd: $(Q) need-model need-refs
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
# one scratch file is sparse, 11.5 GB on paper).  Every run has a directory of its own in
# the one named here, and removes it.
check-gguf: $(Q)
	python3 tests/gguf_check.py $(Q) build/gguf-tmp$(patsubst q4asm%,%,$(notdir $(Q)))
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
# T-ISA, the part on the small file alone: no model needed.
.PHONY: check-isa-file
check-isa-file: $(Q)
	python3 tests/isa_check.py $(Q)
# T-HC: the hyper-connection mix, called from a small program of its own, against NumPy with
# every level of kernels the processor has; no model needed.
.PHONY: check-hc
check-hc: $(Q)
	python3 tests/hc_check.py build $(Q)
# T-KEEP: which kept conversation gives way (src/zpark.s, option -c), and the file of -k
# written, read and damaged, in a program of its own with stand-ins for the model; no model
# needed.  It writes some hundred MB below the directory for temporary files (TMPDIR).
.PHONY: check-keep
check-keep: q4asm
	python3 tests/keep_check.py build
# T-LORA: synthetic GGUF adapter checked against NumPy.
.PHONY: check-lora
check-lora: $(Q)
	python3 tests/lora_check.py $(Q)
# T-KFILE: the kernels for K rows in the file's form (src/kfile.inc, with every level the
# processor has) and for Q8_0 rows against NumPy on gguf-py weights, one activation and
# several; no model needed, gguf-py from GGUF_PY or an installed gguf package.
# KFILE_THREADS=1 runs it with one thread only (the check's own choice: 1 2 4).
.PHONY: check-kfile
KFILE_THREADS ?=
check-kfile: $(Q)
	python3 tests/kfile_check.py --bits $(A64_KFILE_BITS) $(Q) $(KFILE_THREADS)
# T-TOKFILE: the tokenizer on a vocabulary the test writes, against a tokenizer in Python
# (T-TOK is the check against llama.cpp on the model's vocabulary).  The texts that are no
# UTF-8 have no such reference: for them, and for all, the ids must have the checksum
# recorded above for the port.  No model needed.
.PHONY: check-tokfile
check-tokfile: $(Q)
	python3 tests/tokfile_check.py --bits $(A64_TOKFILE_BITS) $(Q)
# T-Q8CONVERT: tools/q8_convert.py on files the test writes: the rule against exact
# fractions, the overlay and the whole file against each other in the engine, damaged
# files.  No model needed.
.PHONY: check-q8convert
check-q8convert: $(Q)
	python3 tests/q8convert_check.py $(Q)
# T-CTX: a conversation beyond 98,304 tokens, the limit before D82.  About 25 minutes, so
# not part of `make check`.  Starts its own server.
check-ctx: $(Q) need-model
	python3 tests/ctx_check.py $(PORT) $(Q) $(GGUF)
# T-PLACE: the code of the files that are not src/main.s and not z*.s (but the zk_*.s,
# which hold kernels) lies where tests/place.txt records it: every code symbol, where the
# code of each file begins and how long it is, and for the files with the kernels and the
# code measured around them where the instructions begin inside each symbol; and the
# constants and variables of the files have the sizes, and begin at the places within a
# page, that are recorded.  Not seen: code that moves between two symbols of a file
# without kernels.  Of the Linux build, whatever Q is.
# `python3 tests/place_check.py --write q4asm tests/place.txt` renews the list and prints
# what the commit has to explain.  No model needed; reads the objects with nm and objdump.
.PHONY: check-place
check-place: q4asm
	python3 tests/place_check.py q4asm tests/place.txt
# T-STUB: requests that wait at the server (src/zserve.s, and what http.s, chat.s, gen.s and
# fiber.s do with several requests), over HTTP on free ports of 127.0.0.1, with
# tests/serve_stub.s in the place of the model and the tokenizer.  It links the objects of
# the Linux build, whatever Q is.  About a quarter of a minute; no model needed.
.PHONY: check-serve-stub
check-serve-stub: q4asm
	python3 tests/serve_stub_check.py build
# T-ABS: tests/abs_check.py on the objects of the three builds (its head says what it asks
# of them; src/macos.s has code in the macOS builds only).  No model needed.
.PHONY: check-abs
check-abs: q4asm q4asm-macos q4asm-macemu
	python3 tests/abs_check.py build build/mac build/macemu
# tests/io_check.py on the program (its head says what it asks of it).  No model needed.
.PHONY: check-io
check-io: $(Q)
	python3 tests/io_check.py $(Q)
# T-MACHO: q4asm-macos is a Mach-O file the loader of macOS 10.14 accepts, read with
# llvm-objdump (LLVM; the check fails where it is not installed, LLVM_OBJDUMP names it
# where it has another name), and holds the segments of the ELF file it was made from.
# No model needed.
.PHONY: check-macho
check-macho: q4asm-macos
	python3 tests/macho_check.py q4asm-macos build/mac/q4asm.elf
# T-MACEMU, the part that needs no model: the checks below through the macOS build's
# engine with tests/darwin_emu.s in the place of the kernel.  They are the checks without
# a model that start the program they are given.  The others have nothing to run there:
# T-LIVE starts no engine, T-PLACE and T-ABS read objects, T-HC, T-KEEP and T-STUB link
# the objects of the Linux build with drivers of their own, T-MACHO reads
# q4asm-macos, T-MACENV starts both builds itself, T-INSTALL is about an installer for
# Linux with systemd, and T-MAKE is about this file.
# With the model, by hand: `make check-batch check-two Q=./q4asm-macemu` (T-SRV does not
# pass through it as it is written: docs/machines/mbp2019.md).
MACEMU_CHECKS := check-args check-gguf check-list check-dequant check-exp check-math check-linear check-lora check-kfile check-tokfile check-q8convert check-isa-file check-io
.PHONY: check-macemu
check-macemu: q4asm-macemu
	$(MAKE) $(MACEMU_CHECKS) Q=./q4asm-macemu
# T-MACENV: the macOS build asks the system for its memory (hw.memsize), and the stand-in
# answers with the MacBook's 8 GiB; the Linux build prints the machine's.  No model needed.
.PHONY: check-macenv
check-macenv: q4asm q4asm-macemu
	python3 tests/macenv_check.py ./q4asm ./q4asm-macemu
# T-INSTALL: deploy/install, the installer of the systemd user service, with stand-ins for
# systemctl, loginctl, journalctl and the engine, and model files that are headers only;
# what it says to the engine is also tried on the program itself.  No model, no systemd.
.PHONY: check-install
check-install: $(Q)
	python3 tests/install_check.py $(Q)
# T-MAKE: the targets of this file against themselves: every check is in `check` or named
# as left out, those without a model are all in check-nomodel and, where they are given
# the program, in check-macemu; `check` asks for the model and the dumps before a check
# loads the model; check-fwd stops without both dumps; the three checksums above that no
# other target of `check` compares are those the engine writes.  No model needed.
.PHONY: check-make
check-make: $(Q)
	python3 tests/make_check.py $(Q)
# The checks that need no model, no llama.cpp tree and no server.  They need Python with
# NumPy and gguf-py (GGUF_PY or an installed gguf package) and, for T-MACHO, llvm-objdump.
.PHONY: check-nomodel
check-nomodel: check-place check-live check-args check-gguf check-list check-dequant check-exp check-math check-linear check-lora check-kfile check-tokfile check-q8convert check-isa-file check-hc check-serve-stub check-keep check-io check-abs check-macho check-macemu check-macenv check-install check-make
# All checks but T-CTX above and check-a64: those without the model first, then
# need-model, need-refs and build/ref (which asks for W), so that a tree without the
# model, the dumps of `make refs` or the llama.cpp tree is told so before the first check
# loads the model.
check: check-nomodel need-model need-refs build/ref check-isa check-tok check-chat check-fwd check-batch check-two check-spec check-srv check-again
clean:
	rm -rf build q4asm q4asm-macos q4asm-macemu q4asm-a64
.PHONY: clean refs check-gguf check-fwd check-tok check-chat check-batch check-two check-spec check-srv check-again check-ctx check check-isa q4g
