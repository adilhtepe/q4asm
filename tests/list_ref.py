#!/usr/bin/env python3
"""Print the tensor table of GGUF files in the format of `q4asm list`, from gguf-py (reference)."""
import sys
sys.path.insert(0, "/home/claude/llama.cpp-ivy-bridge/output/goal40/src-qwen4/gguf-py")
from gguf import GGUFReader
for path in sys.argv[1:]:
    for t in GGUFReader(path).tensors:
        print(f"{t.name}\t{int(t.tensor_type)}\t{','.join(str(int(d)) for d in t.shape)}\t{t.data_offset}")
