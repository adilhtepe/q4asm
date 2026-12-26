#!/usr/bin/env python3
"""Converts the matrices that a model file holds in BF16 to Q8_0.

The engine multiplies BF16 (and F16, F32) with its float kernel; Q8_0 rows whose length
is a multiple of 256 go through the integer kernel, which is faster and reads 34 bytes
where BF16 has 64. What that gave on the development server, and what was tested of the
answers, is in docs/machines/dl360p.md ("The served model since 2026-12-25"). The
conversion loses precision, so its result is a file of its own that is named on the
command line; the model file is only read.

  q8_convert.py plan   [--overlay | --whole] [--floats] MODEL...
  q8_convert.py write  [--overlay | --whole] [--floats] [--max-error P] OUT MODEL...
  q8_convert.py verify [--overlay | --whole] [--floats] OUT MODEL...

MODEL... are the files of the model in the order the engine gets them, every file of a
split model.

--overlay (the default): OUT holds the converted matrices alone, under their own names.
The engine reads several files and takes the first tensor of a name, so OUT goes BEFORE
the model: `q4asm serve 8189 OUT MODEL...`. Behind the model it changes nothing, without
a message. The matrices it covers are still copied into memory with the others when the
model is loaded; no product reads them. With -M the draft block (blk.40.*) comes from
the file of -M, whatever OUT holds.

--whole: OUT is a complete model: the metadata as it was, byte for byte, every other
tensor as it was, new offsets. Of a split model one file is written for each, with the
names OUT-00001-of-0000N.gguf (OUT without its .gguf), and all are written, those too in
which nothing changes; the keys split.* stay as they are.

plan writes nothing: it lists what would be converted, with the relative error of each
matrix (the root of the sum of the squared differences over that of the squared values),
what stays and why, and the sizes. write converts, reads the result back as verify does
and only then gives it its name: until then it is OUT.part. It never replaces a file, and
stops when the disk has too little room. Of a split model all files get their names or
none. verify compares a result with the model: what is not converted byte for byte, and
what is with a second calculation, in double precision and integers. All three read and
write in pieces of 1 MiB.

What is converted: matrices (two dimensions; further ones are 1) in BF16, with --floats in F16 and F32 too,
whose rows are a multiple of 256 and at most 8,192 long, and whose name is one of
MEASURED or OTHERS below: those the engine uses in a plain product and nowhere else.
Not converted are the indexer's projections (indexer.*) and the router (ffn_gate_inp),
whose results only choose cells or experts, the convolutions (rows of 4), the lookup
tables, and the output layer, whose rows the draft head copies too.

The rule is ggml's (quantize_row_q8_0_ref), bit for bit: for 32 values the scale is the
largest magnitude / 127, a value is multiplied by 1 / scale and rounded, halves away from
zero, all in float32; the scale is stored in half precision. Refused are values that are
not finite, and blocks whose scale, or 1 / scale, is not: for those ggml's result is
infinite or not defined.

Exit status: 0; 1 with a message on stderr when a file is refused or a comparison
fails; 2 for a wrong command line. Needs NumPy.
"""
import argparse
import errno
import mmap
import os
import re
import shutil
import struct
import sys

import numpy as np

PIECE = 1 << 20                     # bytes read at a time
F32, F16, Q8_0, BF16 = 0, 1, 8, 30
# ggml type -> (name, values per block, bytes per block): the types the engine reads
TYPES = {F32: ("F32", 1, 4), F16: ("F16", 1, 2), Q8_0: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144),
         13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 20: ("IQ4_NL", 32, 18), BF16: ("BF16", 1, 2)}
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}   # GGUF value type -> bytes
# The matrices of the conversion that was measured and whose answers were tested ...
MEASURED = re.compile(rb"(output_hc_(down|up)|blk\.\d+\.(hc_(attn|ffn)_(down_inject|up)|"
                      rb"ssm_beta_alpha|nextn\.hc_head_(down|up)))\.weight")
# ... and the others of the engine's plain products, which that model had in K types.
OTHERS = re.compile(rb"blk\.\d+\.(attn_(q|k|v|output|qkv_gate)|ssm_out|ffn_(gate|up|down)_shexp|"
                    rb"ple_(key|value)|nextn\.eh_proj)\.weight")
STAYS = ((re.compile(rb"blk\.\d+\.indexer\..*"), "chooses the cells attention reads"),
         (re.compile(rb"blk\.\d+\.ffn_gate_inp\.weight"), "chooses the experts"),
         (re.compile(rb"(token_embd|per_layer_token_embd)\.weight"), "a lookup table"),
         (re.compile(rb"output\.weight"), "the output layer"))
RULE = b"q4asm.q8.rule"             # keys of an overlay, which no other reader needs
SOURCES, SIZES = b"q4asm.q8.source.names", b"q4asm.q8.source.sizes"


class Refused(Exception):
    pass


def text(name):
    return name.decode("utf-8", "backslashreplace")


def pad(n, align):
    return -n % align


class Tensor:
    """name, dims (row length first), kind (ggml type), at (place in the file), size
    (bytes), field (place of the type in the file; the offset follows it), offset (in the
    data section), file (the Model)."""

    @property
    def row(self):
        _, elems, size = TYPES[self.kind]
        return self.dims[0] // elems * size

    def shape(self):
        return "x".join(map(str, self.dims))


class Model:
    """The tables of a GGUF file, read with the checks of the engine's reader."""

    def __init__(self, path):
        self.path = path
        try:
            self.fd = os.open(path, os.O_RDONLY)
            self.length = os.fstat(self.fd).st_size
            if self.length < 24:
                self.stop("too short to be a GGUF file")
            self.map = mmap.mmap(self.fd, 0, prot=mmap.PROT_READ)
        except (OSError, ValueError) as e:
            raise Refused(f"{path}: {e}")
        if self.map[:4] != b"GGUF" or self.word("<I", 4) != 3:
            self.stop("not a GGUF file of version 3")
        count, keys = self.word("<Q", 8), self.word("<Q", 16)
        self.cursor = 24
        self.keys = {}              # key -> (value type, place of the value, its end)
        for _ in range(keys):
            key = self.string()
            kind = self.take("<I")
            at = self.cursor
            self.skip(kind)
            if key in self.keys:        # of two alignments the engine takes the last, of other keys the first
                self.stop(f"the key {text(key)} is in the file twice")
            self.keys[key] = (kind, at, self.cursor)
        self.infos = self.cursor    # the metadata ends here
        self.align = self.number(b"general.alignment", 32)
        if self.keys.get(b"general.alignment", (4,))[0] != 4 or self.align == 0 or self.align & (self.align - 1):
            self.stop("general.alignment is not a u32 power of two")
        self.tensors, names = [], set()
        for _ in range(count):
            t = Tensor()
            t.file, t.name = self, self.string()
            n = self.take("<I")
            if n > 4:
                self.stop(f"{text(t.name)}: more than 4 dimensions")
            t.dims = tuple(self.take("<Q") for _ in range(n)) or (1,)
            t.ndim, t.field = n, self.cursor
            t.kind, t.offset = self.take("<I"), self.take("<Q")
            if t.kind not in TYPES:
                self.stop(f"{text(t.name)}: type {t.kind}, which the engine does not read")
            if t.name in names:
                self.stop(f"{text(t.name)} is in the file twice")
            names.add(t.name)
            self.tensors.append(t)
        self.header = self.cursor
        self.data = self.header + pad(self.header, self.align)
        for t in self.tensors:
            t.size = self.bytes_of(t)
            t.at = self.data + t.offset
            if t.offset % self.align or t.at + t.size > self.length:
                self.stop(f"{text(t.name)}: its data is not aligned or goes past the end of the file")

    def stop(self, why):
        raise Refused(f"{self.path}: {why}")

    def bytes_of(self, t):
        _, elems, _ = TYPES[t.kind]
        if 0 in t.dims or t.dims[0] % elems:
            self.stop(f"{text(t.name)}: a dimension of 0, or rows that are not whole blocks")
        size = t.row
        for d in t.dims[1:]:
            size *= d
        return size

    def word(self, form, at):
        size = struct.calcsize(form)
        if at + size > self.length:
            self.stop("the file ends inside its header")
        return struct.unpack_from(form, self.map, at)[0]

    def take(self, form):
        value = self.word(form, self.cursor)
        self.cursor += struct.calcsize(form)
        return value

    def advance(self, n):
        if n > self.length - self.cursor:
            self.stop("the file ends inside its header")
        self.cursor += n

    def string(self):
        n = self.take("<Q")
        at = self.cursor
        self.advance(n)
        return self.map[at:at + n]

    def skip(self, kind):
        if kind == 8:
            self.advance(self.take("<Q"))
        elif kind == 9:
            kind, n = self.take("<I"), self.take("<Q")
            if kind == 8:
                for _ in range(n):
                    self.advance(self.take("<Q"))
            elif kind in SCALAR:
                self.advance(n * SCALAR[kind])
            else:
                self.stop("an array in the metadata has elements of a type the engine does not read")
        elif kind in SCALAR:
            self.advance(SCALAR[kind])
        else:
            self.stop(f"a metadata value of type {kind}, which the engine does not read")

    def number(self, key, default=None):
        """The value of an integer key."""
        if key not in self.keys:
            return default
        kind, at, end = self.keys[key]
        if kind not in SCALAR or kind in (6, 7, 12):
            self.stop(f"{text(key)} is not a whole number")
        return int.from_bytes(self.map[at:end], "little")

    def value(self, key):
        """The bytes of a value with its type, or None."""
        if key not in self.keys:
            return None
        kind, at, end = self.keys[key]
        return struct.pack("<I", kind) + self.map[at:end]

    def read(self, at, size):
        """`size` bytes at a place: read, not mapped, so that they do not stay with the process."""
        parts = []
        while size:
            part = os.pread(self.fd, size, at)
            if not part:
                self.stop("the file became shorter while it was read")
            parts.append(part)
            at, size = at + len(part), size - len(part)
        return parts[0] if len(parts) == 1 else b"".join(parts)

    def pieces(self, t, rows=False):
        """The data of a tensor in pieces, of whole rows if asked for."""
        step = max(1, PIECE // t.row) * t.row if rows else PIECE
        for start in range(0, t.size, step):
            yield start, self.read(t.at + start, min(step, t.size - start))


# ---- The rule

def floats(raw, kind):
    """The values of a piece as float32, exactly, 32 in a row."""
    if kind == BF16:
        x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    elif kind == F16:
        x = np.frombuffer(raw, "<f2").astype(np.float32)
    else:
        x = np.frombuffer(raw, "<f4")
    return x.reshape(-1, 32)


def quantize(x):
    """float32 (blocks, 32) -> the bytes (blocks, 34), and which blocks cannot be converted.
    Every step in float32, as ggml's C code has them."""
    with np.errstate(all="ignore"):
        peak = np.abs(x).max(axis=1)
        d = peak / np.float32(127)
        inverse = np.where(d != 0, np.float32(1) / d, np.float32(0))
        scale = d.astype("<f2")
        bad = ~(np.isfinite(peak) & np.isfinite(inverse) & np.isfinite(scale))
        if bad.any():
            return None, bad
        y = x * inverse[:, None]
        size = np.abs(y)
        whole = np.floor(size)      # halves away from zero: np.round would take the even one
        whole += size - whole >= np.float32(0.5)
    out = np.empty((len(x), 34), np.uint8)
    out[:, :2] = scale.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = np.copysign(whole, y).astype(np.int8).view(np.uint8)
    return out, bad


def decoded(blocks):
    """What Q8_0 blocks stand for, in double precision."""
    scale = blocks[:, :2].copy().view("<f2").astype(np.float64)
    return blocks[:, 2:].view(np.int8) * scale


def again(raw, kind):
    """The same bytes by another way, for verify: the values put together from their bits,
    the float32 steps as double precision rounded once, the half precision scale as an
    integer. None where the rule has no result."""
    low, bias, top = {BF16: (7, 134, 255), F16: (10, 25, 31), F32: (23, 150, 255)}[kind]
    u = np.frombuffer(raw, "<u4" if kind == F32 else "<u2").astype(np.int64).reshape(-1, 32)
    exponent, fraction = (u >> low) & top, u & ((1 << low) - 1)
    if (exponent == top).any():
        return None
    size = np.ldexp((fraction + ((exponent > 0) << low)).astype(np.float64),
                    (np.maximum(exponent, 1) - bias).astype(np.int32))
    negative = (u >> (15 if kind != F32 else 31)) & 1

    def single(v):
        with np.errstate(over="ignore", under="ignore"):
            return v.astype(np.float32).astype(np.float64)
    d = single(size.max(axis=1) / 127)
    inverse = np.zeros_like(d)
    inverse[d > 0] = single(1 / d[d > 0])
    power = np.where(d > 0, np.maximum(np.frexp(d)[1] - 1, -14), -14)   # d = 1.x * 2^power, or
                                                    # 0.x * 2^-14 below the normal values
    code = (power + 14) * 1024 + np.rint(np.ldexp(d, 10 - power))
    if np.isinf(inverse).any() or (code >= 31 * 1024).any():
        return None
    q = np.trunc(single(size * inverse[:, None]) + 0.5).astype(np.int64)
    out = np.empty((len(u), 34), np.uint8)
    out[:, 0], out[:, 1] = code.astype(np.int64) & 255, code.astype(np.int64) >> 8
    out[:, 2:] = np.where(negative == 1, -q, q) & 255
    return out


def convert(t, put=None):
    """Converts a matrix, hands the bytes to `put` and returns its relative error."""
    wrong = total = 0.0
    for start, raw in t.file.pieces(t, rows=True):
        x = floats(raw, t.kind)
        blocks, bad = quantize(x)
        if blocks is None:
            at = int(np.argmax(bad))
            row, block = divmod(start // t.row * (t.dims[0] // 32) + at, t.dims[0] // 32)
            why = ("a value that is not finite" if not np.isfinite(x[at]).all()
                   else f"values up to {np.abs(x[at]).max():.3g}, for which Q8_0 has no finite scale")
            t.file.stop(f"{text(t.name)}, row {row}, values {32 * block} to {32 * block + 31}: {why}")
        exact = x.astype(np.float64)
        wrong += float(((exact - decoded(blocks)) ** 2).sum())
        total += float((exact ** 2).sum())
        if put:
            put(blocks.tobytes())
    return (wrong / total) ** 0.5 if total else 0.0


# ---- What is converted

def stays(t, with_floats):
    """Why a tensor is not converted; None for one that is."""
    if t.kind not in (BF16, F16, F32):
        return "quantized"
    for names, why in STAYS:
        if names.fullmatch(t.name):
            return why
    if t.ndim < 2 or any(d != 1 for d in t.dims[2:]):   # some writers give a matrix 4 dimensions
        return "not a matrix"
    if t.dims[0] % 256 or t.dims[0] > 8192:
        return "rows that are no multiple of 256, or longer than 8192"
    if not (MEASURED.fullmatch(t.name) or OTHERS.fullmatch(t.name)):
        return "not a name this tool knows as a plain product"
    if t.kind != BF16 and not with_floats:
        return "converted with --floats only"
    return None


def q8_size(t):
    return t.size // TYPES[t.kind][2] // 32 * 34


def open_models(paths, whole):
    """The files, with their split.* keys checked, and the tensors the engine finds in them."""
    models = [Model(p) for p in paths]
    split = [m for m in models if m.number(b"split.count", 0) > 1]
    if split:
        n, first = split[0].number(b"split.count"), models.index(split[0])
        numbers = [m.number(b"split.no") for m in split]
        if (numbers != list(range(n)) or models[first:first + n] != split
                or any(m.number(b"split.count") != n for m in split)):
            raise Refused(f"{split[0].path} is one of {n} files of a split model: all are needed, in their order")
        said = {m.number(b"split.tensors.count") for m in split} - {None}
        if said - {sum(len(m.tensors) for m in split)}:
            raise Refused("the files of the split model do not hold the number of tensors that "
                          "split.tensors.count states")
    if whole and len(models) != max(1, len(split)):
        raise Refused("--whole converts one model: one file, or the files of one split model")
    seen, found = set(), []
    for m in models:
        for t in m.tensors:
            if t.name not in seen:
                found.append(t)
            elif whole:
                raise Refused(f"{text(t.name)} is in two of the files")
            seen.add(t.name)
    return models, found


def chosen(found, with_floats):
    return [t for t in found if stays(t, with_floats) is None]


# ---- Layouts

def string(raw):
    return struct.pack("<Q", len(raw)) + raw


def overlay_header(models, tensors):
    """The header of an overlay, padded. Few keys: the engine takes the first value of a
    key too, and compares every file's with its own numbers."""
    keys = []
    architecture = next((v for v in (m.value(b"general.architecture") for m in models) if v), None)
    if architecture:
        keys.append(string(b"general.architecture") + architecture)
    keys.append(string(b"general.quantization_version") + struct.pack("<II", 4, 2))
    keys.append(string(RULE) + struct.pack("<II", 4, 1))
    keys.append(string(SOURCES) + struct.pack("<IIQ", 9, 8, len(models))
                + b"".join(string(os.fsencode(os.path.basename(m.path))) for m in models))
    keys.append(string(SIZES) + struct.pack("<IIQ", 9, 10, len(models))
                + b"".join(struct.pack("<Q", m.length) for m in models))
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(keys)) + b"".join(keys)
    offset = 0
    for t in tensors:
        head += string(t.name) + struct.pack(f"<I{t.ndim}QIQ", t.ndim, *t.dims, Q8_0, offset)
        offset += q8_size(t) + pad(q8_size(t), 32)
    head += bytes(pad(len(head), 32))
    return head, len(head) + offset


def whole_header(model, convert_these):
    """The header of the converted file, padded: the bytes of the model's with the types and
    offsets changed. The offsets follow each other in the order of the table, which is what
    llama.cpp asks of a file."""
    head = bytearray(model.map[:model.header])
    offset = 0
    for t in model.tensors:
        size, kind = (q8_size(t), Q8_0) if t in convert_these else (t.size, t.kind)
        struct.pack_into("<IQ", head, t.field, kind, offset)
        offset += size + pad(size, model.align)
    head += bytes(model.data - model.header)
    return bytes(head), len(head) + offset


def whole_names(out, models):
    if models[0].number(b"split.count", 0) <= 1:
        return [out]
    base = out[:-5] if out.endswith(".gguf") else out
    return [f"{base}-{i + 1:05d}-of-{len(models):05d}.gguf" for i in range(len(models))]


# ---- verify

def compare_converted(t, new, faults):
    if (new.kind, new.dims) != (Q8_0, t.dims):
        faults.append(f"{text(t.name)}: {TYPES[new.kind][0]} {new.shape()}, not Q8_0 {t.shape()}")
        return
    at = new.at
    for start, raw in t.file.pieces(t, rows=True):
        want = again(raw, t.kind)
        if want is None:
            t.file.stop(f"{text(t.name)}: values that cannot be converted")
        if new.file.read(at, want.size) != want.tobytes():
            faults.append(f"{text(t.name)}: not the Q8_0 of the model's values, from row {start // t.row} on")
            return
        at += want.size


def compare_overlay(path, models, tensors):
    new, faults = Model(path), []
    known = {b"general.architecture", b"general.quantization_version", RULE, SOURCES, SIZES}
    if RULE not in new.keys:
        new.stop("not an overlay this tool wrote")
    for key in sorted(set(new.keys) - known):
        faults.append(f"the key {text(key)}, which the engine would take in the place of the model's")
    architecture = next((v for v in (m.value(b"general.architecture") for m in models) if v), None)
    if new.value(b"general.architecture") != architecture:
        faults.append("general.architecture is not the model's")
    have, want = {t.name: t for t in new.tensors}, {t.name for t in tensors}
    faults += [f"{text(n)} is missing" for n in sorted(want - set(have))]
    faults += [f"{text(n)} is not one of the matrices to convert" for n in sorted(set(have) - want)]
    for t in tensors:
        if t.name in have:
            compare_converted(t, have[t.name], faults)
    return faults


def compare_whole(path, model, convert_these):
    new, faults = Model(path), []
    if (new.header, new.infos) != (model.header, model.infos):
        return ["the metadata or the tensor table has another length"]
    head = bytearray(new.map[:new.header])
    for t in model.tensors:         # with the model's types and offsets the header is the model's
        head[t.field:t.field + 12] = model.map[t.field:t.field + 12]
    if head != model.map[:model.header]:
        at = next(i for i in range(len(head)) if head[i] != model.map[i])
        return [f"the {'metadata' if at < model.infos else 'tensor table'} differs from the model's at byte {at}"]
    offset = 0
    for t, n in zip(model.tensors, new.tensors):
        if n.offset != offset:
            faults.append(f"{text(t.name)}: its data is at {n.offset}, not at {offset} behind the tensor before it")
        offset = n.offset + n.size + pad(n.size, new.align)
        if t in convert_these:
            compare_converted(t, n, faults)
        elif n.kind != t.kind:
            faults.append(f"{text(t.name)}: {TYPES[n.kind][0]}, not {TYPES[t.kind][0]}")
        elif any(new.read(n.at + start, len(raw)) != raw for start, raw in model.pieces(t)):
            faults.append(f"{text(t.name)}: its data differs from the model's")
    if new.length != new.data + offset:
        faults.append(f"{new.length} bytes long, not {new.data + offset}")
    return faults


# ---- write

class Output:
    """A file that has the name <path>.part until it is finished."""

    def __init__(self, path):
        self.path, self.part, self.named = path, path + ".part", False
        try:
            self.fd = os.open(self.part, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            raise Refused(f"{self.part} exists: another run writes it, or one that was stopped left it")
        self.at = 0

    def put(self, raw):
        self.at += len(raw)
        view = memoryview(raw)
        while view:
            view = view[os.write(self.fd, view):]

    def close(self):
        os.fsync(self.fd)
        os.fchmod(self.fd, os.fstat(self.fd).st_mode & 0o444)     # (what the umask left, without writing)
        os.close(self.fd)
        self.fd = None

    def finish(self):
        """The name, unless a file took it meanwhile (a rename would replace that file)."""
        try:
            os.link(self.part, self.path)
        except FileExistsError:
            raise Refused(f"{self.path} exists")
        except OSError as e:
            if e.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EMLINK):
                raise
            if os.path.lexists(self.path):      # a file system without links
                raise Refused(f"{self.path} exists")
            os.rename(self.part, self.path)
        self.named = True
        self.drop()

    def drop(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if os.path.lexists(self.part):
            os.unlink(self.part)


def write(args, models, tensors):
    these = set(tensors)
    if args.whole:
        jobs = [(path, *whole_header(m, these), m.tensors, m.align)
                for path, m in zip(whole_names(args.out, models), models)]
    else:
        jobs = [(args.out, *overlay_header(models, tensors), tensors, 32)]
    for path, *_ in jobs:
        if os.path.lexists(path):
            raise Refused(f"{path} exists; this tool replaces no file")
    need = sum(total for _, _, total, _, _ in jobs)
    where = os.path.dirname(os.path.abspath(args.out))
    free = shutil.disk_usage(where).free
    if free < need:
        raise Refused(f"{where} has {free:,} bytes free, {need:,} are needed")
    outputs, worst = [], (0.0, b"")
    try:
        for path, head, total, order, align in jobs:
            out = Output(path)
            outputs.append(out)
            out.put(head)
            for t in order:
                if t in these:
                    error = convert(t, out.put)
                    worst = max(worst, (error, t.name))
                    if error * 100 > args.max_error:
                        raise Refused(f"{text(t.name)}: a relative error of {error:.2%}, more than "
                                      f"--max-error {args.max_error:g}")
                else:
                    for _, raw in t.file.pieces(t):
                        out.put(raw)
                out.put(bytes(pad(out.at, align)))
            if out.at != total:
                raise Refused(f"{out.part} has {out.at} bytes, not {total}: a fault of this tool")
            out.close()
        faults = check(args.whole, [o.part for o in outputs], models, tensors)
        if faults:
            raise Refused("the file read back is not what it should be:\n  " + "\n  ".join(faults))
        for out in outputs:
            out.finish()
    except BaseException:
        for out in outputs:             # no part of a split model under its final name
            if out.named:
                os.unlink(out.path)
        raise
    finally:
        for out in outputs:
            out.drop()
    before, after = sum(t.size for t in tensors), sum(map(q8_size, tensors))
    print(f"{len(tensors)} matrices, {before:,} bytes, are {after:,} in Q8_0; "
          f"largest relative error {worst[0]:.2%} ({text(worst[1])}); read back and compared")
    untried = sum(MEASURED.fullmatch(t.name) is None for t in tensors)
    if untried:
        print(f"{untried} of them are not among the matrices that were measured (plan names them)")
    for path, _, total, _, _ in jobs:
        print(f"{path}: {total:,} bytes")
    if not args.whole:
        print("Give it to the engine before the model: " + " ".join([args.out] + args.model))


def check(whole, paths, models, tensors):
    if not whole:
        return compare_overlay(paths[0], models, tensors)
    these = set(tensors)
    return [f"{p}: {fault}" for p, m in zip(paths, models) for fault in compare_whole(p, m, these)]


def plan(args, models, found, tensors):
    these, worst = set(tensors), 0.0
    print("Converted to Q8_0:")
    for t in tensors:
        error = convert(t)
        worst = max(worst, error)
        note = "" if MEASURED.fullmatch(t.name) else "  (not among the matrices that were measured)"
        print(f"  {text(t.name)}  {TYPES[t.kind][0]} {t.shape()}  {t.size:,} -> {q8_size(t):,} bytes  "
              f"error {error:.2%}{note}")
    if not tensors:
        print("  nothing")
    rest = [t for t in found if t not in these and t.kind in (BF16, F16, F32) and t.ndim > 1]
    if rest:
        print("Not converted (tensors in floats with more than one dimension):")
        for t in rest:
            print(f"  {text(t.name)}  {TYPES[t.kind][0]} {t.shape()}  {t.size:,} bytes: {stays(t, args.floats)}")
    if tensors:
        before, after = sum(t.size for t in tensors), sum(map(q8_size, tensors))
        print(f"{len(tensors)} matrices, {before:,} bytes, would be {after:,}; largest relative error {worst:.2%}")
        if args.whole:
            size = sum(whole_header(m, these)[1] for m in models)
        else:
            size = overlay_header(models, tensors)[1]
        print(f"The {'whole model' if args.whole else 'overlay'} would have {size:,} bytes")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "write", "verify"):
        p = commands.add_parser(name)
        form = p.add_mutually_exclusive_group()
        form.add_argument("--overlay", action="store_true", help="the converted matrices alone (the default)")
        form.add_argument("--whole", action="store_true", help="a complete model")
        p.add_argument("--floats", action="store_true", help="convert F16 and F32 matrices too, not BF16 alone")
        if name == "write":
            p.add_argument("--max-error", type=float, default=2.0, metavar="P",
                           help="refuse a matrix with a relative error above P per cent (2)")
        if name != "plan":
            p.add_argument("out")
        p.add_argument("model", nargs="+")
    args = parser.parse_args(argv)
    try:
        models, found = open_models(args.model, args.whole)
        tensors = chosen(found, args.floats)
        if args.command == "plan":
            plan(args, models, found, tensors)
            return 0
        if not tensors:
            raise Refused("nothing to convert (plan says why)")
        if args.command == "write":
            write(args, models, tensors)
            return 0
        paths = whole_names(args.out, models) if args.whole else [args.out]
        faults = check(args.whole, paths, models, tensors)
        for fault in faults:
            print(f"q8_convert: {fault}", file=sys.stderr)
        if not faults:
            print(f"{', '.join(paths)}: {len(tensors)} converted matrices as calculated again"
                  + (", everything else as in the model" if args.whole else ""))
        return 1 if faults else 0
    except (Refused, OSError) as e:
        print(f"q8_convert: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
