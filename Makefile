# q4asm: Qwen4 inference engine in x86-64 assembly (GNU as, Intel syntax, no libc)
SRC := $(wildcard src/*.s)
OBJ := $(SRC:src/%.s=build/%.o)
q4asm: $(OBJ)
	ld -static -o $@ $(OBJ)
build/%.o: src/%.s src/defs.inc
	@mkdir -p build
	as --64 -I src -o $@ $<
clean:
	rm -rf build q4asm
.PHONY: clean
