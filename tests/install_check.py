#!/usr/bin/env python3
"""T-INSTALL: deploy/install, the installer of the systemd user service.

The program runs in a directory of its own with a home of its own, stand-ins for
`systemctl`, `loginctl` and `journalctl` first in PATH, a stand-in for the engine, model
files that are a GGUF header and a hole, and a /proc and /sys written here.  The stand-in
for systemctl keeps a unit as systemd does where the installer depends on it: it loads
the unit file at `daemon-reload` only, starts what ExecStart says, starts a process that
fails again, and refuses the fifth start until `reset-failed`.  Asked is:

- the choices: whether the engine copies the weights, -P, -c, -s, the times, against
  numbers worked out by hand; the name and the header of the file of kept conversations
  against a second calculation; the constants the installer repeats against src/;
- that `plan`, every refusal (each named below) and a model the engine refuses leave the
  directory tree and the service as they were;
- installing, changing and going back: the commands given, the release directories, the
  unit before byte for byte, a new server that ends at once, ends later, never answers, is
  another program or names another model, commands that fail, units written by hand (a %h,
  a program started through another), output that nobody reads, two runs at once, and an
  installer that is gone before, at or after any of its renames, on the way back too;
- the line of options and the listing with the real program, which must take them, and
  must refuse the model file, which has no metadata.

What this cannot show: that systemd takes the unit and does what the stand-in does.  No
model, no systemd, no root, no network but 127.0.0.1.

Usage: install_check.py <q4asm> [<installer>]    (deploy/install beside tests/ otherwise)
"""
import ctypes
import fcntl
import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALLER = os.path.join(HERE, "..", "deploy", "install")
GIB, MIB = 1 << 30, 1 << 20
failures = checks = 0
counting = threading.Lock()


def load(path):
    sys.dont_write_bytecode = True
    loader = importlib.machinery.SourceFileLoader("q4asm_install", path)
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("q4asm_install", loader))
    loader.exec_module(module)
    return module


# How the program is started below: `install_check.py --run <directory> <installer> <words>`.
# The places of /proc and /sys, the free space and a failing rename come from here, so the
# installer itself has no switch for tests.
def run_installer(world, path, words):
    m = load(path)
    m.PROC, m.SYS = world + "/proc", world + "/sys"
    if os.path.exists(world + "/free"):
        m.free_bytes = lambda path: int(open(world + "/free").read())
    if os.path.exists(world + "/rename"):
        how, count = open(world + "/rename").read().split()
        left, replace = [int(count)], os.replace

        def failing(a, b):
            left[0] -= 1
            if left[0] == 0 and how == "fail":
                raise OSError(5, "Input/output error", b)
            if left[0] == 0 and how == "before":
                os._exit(99)
            replace(a, b)
            if left[0] == 0:
                os._exit(99)
        os.replace = failing
    sys.argv = [path, *words]
    sys.exit(m.main(words))


ENGINE = r'''#!@PYTHON@ -IS
# stand-in for q4asm; @NOTE@
import os, struct, sys, time
W, MODE, KEPT, a = "@WORLD@", "@MODE@", @KEPT@, sys.argv[1:]
def end(text):
    sys.stderr.write(text + "\n"); sys.exit(1)
USAGE = "usage: q4asm [-t <n>] [-s <n>]" + (" [-c <kept conversations, 1 to 16>]" if KEPT else "") + " [-k <file>] <command>"
if not a: end(USAGE)
if a == ["env"]:
    if MODE == "old": end(USAGE)
    print(open(W + "/env").read(), end=""); sys.exit()
o = {}
while a and a[0].startswith("-"):
    n = 0 if a[0] == "-P" else 2 if a[0] == "--lora-scaled" else 1
    if a[0] == "-c" and not KEPT: end(USAGE)
    o[a[0]] = a[1:1 + n]; a = a[1 + n:]
if a[0] == "test-exp":
    sys.stdout.write("x" * 72004)
elif a[0] == "list":
    for path in a[1:]:
        with open(path, "rb") as f: h = f.read(1 << 20)
        if h[:4] != b"GGUF": end("q4asm: not a GGUF version 3 file")
        n, at = struct.unpack_from("<Q", h, 8)[0], 24
        for _ in range(n):
            l = struct.unpack_from("<Q", h, at)[0]; name = h[at + 8:at + 8 + l].decode(); at += 8 + l
            d = struct.unpack_from("<I", h, at)[0]; dims = struct.unpack_from("<%dQ" % d, h, at + 4); at += 4 + 8 * d
            kind, off = struct.unpack_from("<IQ", h, at); at += 12
            print(name, kind, ",".join(map(str, dims)), off, sep="\t")
elif a[0] == "render":
    if MODE == "changes": open(W + "/ids.txt", "a").write("9\n")
    if MODE == "refuses": end("q4asm: a token id in the -F file is not in the vocabulary")
    print("<|im_start|>user\n" + open(a[1]).read())
elif a[0] == "serve":
    import socket
    if MODE == "crash": end("q4asm: cannot listen on that port")
    if MODE == "late": time.sleep(1.2)
    if MODE == "dies": time.sleep(1); end("q4asm: out of memory")
    if MODE == "hang": time.sleep(600)
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", int(a[1]))); s.listen(16)
    while True:
        c, _ = s.accept(); r = c.recv(4096)
        b = b'{"status":"ok"}' if b"/health" in r else b'{"data":[{"id":"%s"}]}' % (b"other" if MODE == "other" else b"qwen4-35b-a3b")
        c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(b) + b); c.close()
'''

SYSTEMCTL = r'''#!@PYTHON@ -IS
# stand-in for systemctl --user, with one unit
import json, os, re, signal, subprocess, sys
W = "@WORLD@"
UNIT = "@UNIT@"
a = sys.argv[1:]
if a[:1] != ["--user"]: sys.exit("not --user")
a = a[1:]
open(W + "/log", "a").write(" ".join(a[:1] if a[0] == "show" else a) + "\n")
if os.path.exists(W + "/no-manager"): sys.exit("Failed to connect to user scope bus")
s = {"loaded": None, "enabled": False, "pid": 0, "restarts": 0, "starts": 0, "active": "inactive", "result": "success"}
if os.path.exists(W + "/state"): s.update(json.load(open(W + "/state")))
def save(): json.dump(s, open(W + "/state", "w"))
def words(line):                    # systemd's words: "..." and \, then %%, %h and $$; what
                                    # another % or a single $ would become is left out here
    out, word, quoted, i = [], None, False, 0
    while i < len(line):
        ch = line[i]
        if ch == "\\": word = (word or "") + line[i + 1]; i += 1
        elif ch == '"': quoted = not quoted; word = word or ""
        elif ch == " " and not quoted:
            if word is not None: out.append(word); word = None
        else: word = (word or "") + ch
        i += 1
    if word is not None: out.append(word)
    out = [re.sub("%(.?)", lambda m: {"%": "%", "h": os.environ["HOME"]}.get(m[1], ""), w) for w in out]
    return [re.sub(r"\$(\$|\w*)", lambda m: "$" if m[1] == "$" else "", w) for w in out]
def alive(pid):
    try: return open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError: return False
def spawn():
    s["starts"] += 1
    if s["starts"] > 4:
        s.update(active="failed", result="start-limit-hit", pid=0); return False
    line = [l[10:] for l in s["loaded"].splitlines() if l.startswith("ExecStart=")][-1]
    cmd = words(line)
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=open(W + "/journal", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    s.update(active="active", result="success", pid=p.pid)
    open(W + "/pids", "a").write("%d\n" % p.pid)
    d = W + "/proc/%d" % p.pid
    os.makedirs(d)
    exe = os.path.realpath(cmd[0])
    if os.path.exists(W + "/exe"): exe = open(W + "/exe").read()
    os.symlink(exe, d + "/exe")
    open(d + "/comm", "w").write("q4asm\n")
    open(d + "/cmdline", "w").write("\0".join(cmd) + "\0")
    return True
def kill():
    if s["pid"] and alive(s["pid"]):
        os.kill(s["pid"], signal.SIGKILL)
        while alive(s["pid"]): pass
    if s["pid"]:
        import shutil; shutil.rmtree(W + "/proc/%d" % s["pid"], ignore_errors=True)
    s["pid"] = 0
if s["pid"] and not alive(s["pid"]):        # it ended by itself: Restart=on-failure
    kill(); s["result"] = "exit-code"
    if spawn(): s["restarts"] += 1
    save()
if os.path.exists(W + "/fail"):             # "<command> <times>"
    what, times = open(W + "/fail").read().split()
    if a[0] == what and int(times) > 0:
        open(W + "/fail", "w").write("%s %d" % (what, int(times) - 1)); sys.exit("Failed: Connection timed out")
if a[0] == "show":
    there = s["loaded"] is not None
    for k, v in dict(LoadState="masked" if os.path.exists(W + "/masked") else "loaded" if there else "not-found", ActiveState=s["active"], SubState="running" if s["pid"] else "dead",
                     UnitFileState="enabled" if s["enabled"] else "disabled" if there else "", MainPID=s["pid"], NRestarts=s["restarts"],
                     Result=s["result"], FragmentPath=UNIT if there else "",
                     DropInPaths=open(W + "/dropins").read() if os.path.exists(W + "/dropins") else "",
                     ControlGroup="/unit" if s["pid"] else "").items(): print("%s=%s" % (k, v))
elif a[0] == "daemon-reload": s["loaded"] = open(UNIT, errors="replace").read() if os.path.exists(UNIT) else None
elif a[0] in ("enable", "disable"): s["enabled"] = a[0] == "enable"
elif a[0] == "reset-failed":
    s.update(starts=0, restarts=0)
    if s["active"] == "failed": s["active"] = "inactive"
elif a[0] == "stop": kill(); s["active"] = "inactive"
elif a[0] == "restart":
    if s["loaded"] is None: sys.exit("Unit not found")
    kill()
    if not spawn(): save(); sys.exit("Start request repeated too quickly")
else: sys.exit("stand-in: " + a[0])
save()
'''

ENV = """processor: AVX
kernels:   avx (qdot.s; kfile.inc for the K blocks if the experts stay in the file)
memory:    {ram} MiB
weights:   decided when a model is loaded, by its size
nodes:     2
threads:   4
cpus:      0 1 | 2 3
"""
MOUNTS = """22 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw
30 22 0:40 / @W@/models rw shared:2 - zfs pool/models rw
31 30 8:17 / @W@/models/a\\040b rw shared:3 - xfs /dev/sdb1 rw
"""
# A model of 22.375 GiB of weights, 20 GiB of them experts, 11 GiB of tables (f32, rows of 4 KiB).
MODEL = [("token_embd.weight", 0, [1024, 256 * 1024]), ("per_layer_token_embd.weight", 0, [1024, 10 * 256 * 1024]),
         ("output.weight", 0, [1024, 65536]), ("blk.0.ffn_gate_exps.weight", 0, [1024, 256, 20 * 1024]),
         ("blk.0.attn_q.weight", 0, [1024, 2 * 256 * 1024])]
SMALL = [("token_embd.weight", 0, [1024, 256]), ("per_layer_token_embd.weight", 0, [1024, 256]),
         ("output.weight", 0, [1024, 256]), ("blk.40.nextn.weight", 0, [1024, 256])]
SIZE = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 20: (32, 18), 30: (1, 2)}


def gguf(path, tensors, mtime=1_700_000_000):
    """A GGUF file without metadata whose data is a hole; returns its size."""
    head, at = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0), 0
    for name, kind, dims in tensors:
        count = 1
        for d in dims:
            count *= d
        head += struct.pack("<Q", len(name)) + name.encode() + struct.pack(f"<I{len(dims)}Q", len(dims), *dims)
        head += struct.pack("<IQ", kind, at)
        at += -(-(count // SIZE[kind][0] * SIZE[kind][1]) // 32) * 32
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(-(-len(head) // 32) * 32 + at)
    os.utime(path, (mtime, mtime))
    return os.path.getsize(path)


def tree(path):
    """Every file with its content, every directory with its mode."""
    found = {}
    for top, dirs, files in os.walk(path):
        for name in dirs:
            found[os.path.join(top, name)] = stat.S_IMODE(os.stat(os.path.join(top, name)).st_mode)
        for name in files:
            p = os.path.join(top, name)
            found[p] = (stat.S_IMODE(os.stat(p).st_mode), open(p, "rb").read() if os.path.getsize(p) < MIB else None)
    return found


def expect(what, holds, more=""):
    global failures, checks
    with counting:
        checks += 1
        failures += not holds
    if not holds:
        print(f"T-INSTALL: {what}" + (f": {str(more)[-900:]}" if more != "" else ""))


class World:
    """A machine of its own: home, stand-ins, /proc and /sys, a model and an engine."""

    def __init__(self, ram=128, available=120, kept=True, model=SMALL, path="models/m.gguf"):
        self.d = os.path.realpath(tempfile.mkdtemp(prefix="q4asm-install-"))
        self.home, self.model = self.d + "/home", os.path.join(self.d, path)
        self.unit = self.home + "/.config/systemd/user/q4asm.service"
        self.lib = self.home + "/.local/lib/q4asm"
        self.state = self.home + "/.local/state/q4asm"
        for d in ("bin", "home", "proc/self", "sys/fs/cgroup/unit"):
            os.makedirs(os.path.join(self.d, d))
        gguf(self.model, model)
        self.kept = kept
        self.engine("serves")
        self.put("env", ENV.format(ram=ram * 1024))
        self.memory(ram, available)
        self.put("proc/self/mountinfo", MOUNTS.replace("@W@", self.d))
        self.put("sys/fs/cgroup/unit/memory.stat", f"anon {40 * GIB}\nfile 1\n")
        self.put("free", str(500 * 10 ** 9))
        self.put("linger", "yes")
        self.put("ids.txt", "1\n2\n")
        self.script("bin/systemctl", SYSTEMCTL)
        self.script("bin/loginctl", '#!/bin/sh\ncat "@WORLD@/linger"\n')
        self.script("bin/journalctl", '#!/bin/sh\ntail -n 20 "@WORLD@/journal" 2>/dev/null\n')
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for pid in self.read("pids").split():       # what the stand-in for systemctl started
            try:
                if self.d in open(f"/proc/{pid}/cmdline").read():
                    os.kill(int(pid), signal.SIGKILL)
            except OSError:
                pass
        shutil.rmtree(self.d, ignore_errors=True)

    def put(self, name, text):
        os.makedirs(os.path.dirname(os.path.join(self.d, name)), exist_ok=True)
        with open(os.path.join(self.d, name), "w") as f:
            f.write(text)

    def read(self, name):
        try:
            with open(os.path.join(self.d, name)) as f:
                return f.read()
        except OSError:
            return ""

    def memory(self, ram, available, swap=0):
        self.put("proc/meminfo", f"MemTotal: {ram * MIB} kB\nMemAvailable: {int(available * MIB)} kB\n"
                                 f"SwapTotal: {8 * MIB} kB\nSwapFree: {(8 - swap) * MIB} kB\n")

    def script(self, name, text, **more):
        for key, value in dict(PYTHON=sys.executable, WORLD=self.d, UNIT=self.unit, **more).items():
            text = text.replace(f"@{key}@", str(value))
        self.put(name, text)
        os.chmod(os.path.join(self.d, name), 0o755)

    def engine(self, mode, note=""):
        self.script("q4asm", ENGINE, MODE=mode, KEPT=self.kept, NOTE=note or mode)

    def line(self, command, *words, binary=None, model=True, ids=True):
        """The words that start the installer, and its environment."""
        line = [command]
        if command in ("plan", "apply"):
            line += ["--binary", binary or self.d + "/q4asm", "--port", str(self.port)]
            line += ["--model", self.model] if model else []
            line += ["--draft-ids", self.d + "/ids.txt"] if ids else []
        env = {k: v for k, v in os.environ.items() if not k.startswith(("XDG_", "Q4ASM_"))}
        env.update(HOME=self.home, PATH=self.d + "/bin:" + env["PATH"], http_proxy="http://127.0.0.1:9")
        return [sys.executable, os.path.abspath(__file__), "--run", self.d, INSTALLER, *line, *words], env

    def run(self, command, *words, **more):
        line, env = self.line(command, *words, **more)
        self.put("log", "")
        got = subprocess.run(line, capture_output=True, text=True, env=env, cwd=self.d, timeout=300)
        self.out = got.stdout + got.stderr
        self.did = [line for line in self.read("log").splitlines() if line != "show"]
        return got.returncode

    def words(self):
        """The command line of the unit in the plan or installed, read by systemd's rules as
        the stand-in for systemctl has them."""
        line = re.findall(r"^\s*ExecStart=(.*)$", self.out, re.M)
        scope = {"re": re, "os": os}
        exec(SYSTEMCTL[SYSTEMCTL.index("def words"):SYSTEMCTL.index("def alive")], scope)
        return scope["words"](line[0]) if line else []

    def systemctl(self, *words):
        subprocess.run([self.d + "/bin/systemctl", "--user", *words], env=dict(os.environ, HOME=self.home), check=True)

    def by_hand(self, unit):
        """A unit that the installer has not written, loaded and started."""
        self.put("home/.config/systemd/user/q4asm.service", unit)
        self.systemctl("daemon-reload")
        self.systemctl("restart", "q4asm.service")

    def units(self):
        """Every unit that lies in place or in the directory of the units before."""
        folder = self.lib + "/previous"
        paths = [self.unit] + [os.path.join(folder, n) for n in (os.listdir(folder) if os.path.isdir(folder) else [])]
        return [open(p, "rb").read() for p in paths if os.path.exists(p)]

    def service(self):
        return json.loads(self.read("state") or "{}")

    def bytes(self, previous=False):
        """The unit in place, or the one before it that the installer has kept."""
        try:
            with open(self.lib + "/previous/q4asm.service" if previous else self.unit, "rb") as f:
                return f.read()
        except OSError:
            return None


def value(words, option):
    return words[words.index(option) + 1] if option in words else None


# ---- the choices ----

def choices(m):
    """Functions of the installer on numbers worked out by hand."""
    for kind, size in {0: 12288, 1: 6144, 8: 3264, 12: 1728, 13: 2112, 14: 2520, 20: 1728, 30: 6144}.items():
        expect(f"bytes of a tensor of type {kind}", m.tensor_bytes(kind, [512, 3, 2]) == size, m.tensor_bytes(kind, [512, 3, 2]))
    w = m.weigh(MODEL)
    expect("bytes of the weights", (w.all, w.experts, w.tables) == (22912 * MIB, 20 * GIB, 11 * GIB), vars(w))
    w2 = m.weigh(MODEL + [("blk.40.x.weight", 0, [1024, 256])], [("blk.40.x.weight", 1, [1024, 256]), ("output.weight", 1, [1, 1])])
    expect("the draft block of -M replaces the model's", w2.all == w.all + MIB // 2, w2.all - w.all)
    # A file of converted matrices before the model: both are copied, the first is used.
    over = [("blk.0.attn_q.weight", 8, [1024, 2 * 256 * 1024])]
    matrix = [("blk.0.attn_q.weight", 30, [1024, 2 * 256 * 1024])]
    w2, w3 = m.weigh(over + MODEL), m.weigh(MODEL + matrix)
    expect("a tensor that comes twice is counted twice", w2.all == w.all + 544 * MIB and w3.all == w.all + GIB, (w2.all, w3.all))
    w3 = m.weigh([("output.weight", 1, [1024, 65536])] + MODEL)
    expect("the draft head has rows of the first output layer", w3.all == w.all + 128 * MIB - 64 * MIB, w3.all - w.all)
    model = [t for t in MODEL if t[0] != "blk.0.attn_q.weight"]
    expect("the hint is about the first of them", m.weigh(over + model + matrix).bf16 == 0 and m.weigh(model + matrix).bf16 == 1)
    for name, dims, hint in (("blk.0.ffn_gate_inp.weight", [2048, 256], 0), ("blk.0.indexer.q_proj.weight", [2048, 8], 0),
                             ("blk.0.ssm_out.weight", [2048, 8], 1), ("blk.0.ssm_out.weight", [100, 8], 0),
                             ("blk.0.ssm_out.weight", [2048], 0), ("blk.0.ssm_out.weight", [2048, 8, 2], 0),
                             ("blk.0.ssm_out.weight", [16384, 8], 0)):
        expect(f"BF16 {name} {dims}: a conversion helps {hint}", m.weigh(MODEL + [(name, 30, dims)]).bf16 == hint)
    for text in ("a\nb\t0\t4\t0\n", "a\t99\t4\t0\n", "a\t0\t4\n"):
        try:
            m.parse_list(text)
            expect(f"a listing that is not one: {text!r}", False)
        except m.Stop as e:
            expect(f"a listing that is not one: {text!r}: status", e.status == 3)
    a, b, c = "/m-00001-of-00002.gguf", "/m-00002-of-00002.gguf", "/over.gguf"
    for given, files in (([a], [a, b]), ([c, a], [c, a, b]), ([a, b], [a, b]), ([c, b, a], [c, b, a]), ([c], [c])):
        expect(f"split files of {given}", m.split_files(given) == files, m.split_files(given))
    for text, seconds in (("", 300), ("TimeoutStopSec=120", 300), ("TimeoutStopSec=540", 540), (" TimeoutStopSec = 15min", 900),
                          ("TimeoutStopSec=1h 1min 5s", 3600), ("TimeoutStopSec=10min 5s 900ms", 605),
                          ("TimeoutSec=400", 400), ("TimeoutStopSec=infinity", 3600), ("TimeoutStartSec=900", 300)):
        got = m.stop_seconds(text.encode() + b"\n", None)
        expect(f"the time for a stop with {text!r}", got == seconds, got)
    # The state set as src/model.s sizes it, and the constants of the format.
    state = 30 * (3 * 8192 * 4 + 128 * 128 * 32 * 4) + 9 * 8192 * 4 + 11 * 32 * 128 * 4 + 8192 * 4 + 16
    expect("size of a state set", m.STATE == state, state)
    with open(os.path.join(HERE, "..", "src", "gen.s")) as f:
        gen = f.read()
    with open(os.path.join(HERE, "..", "src", "model.s")) as f:
        sets = re.search(r"^\.equ N_SETS, (\d+)", f.read(), re.M).group(1)
    equ = {k: int(v) for k, v in re.findall(r"^\.equ (N_CK|KEEP_VER|KEEP_CTX), (\d+)", gen, re.M)}
    head = m.kept_header(0x1122334455667788)
    ctx = equ["KEEP_CTX"]
    want = b"q4kept01" + b"".join(n.to_bytes(8, "little") for n in (
        equ["KEEP_VER"], ctx, equ["N_CK"], state, 11 * (2 * ctx * 1024 + ctx // 4 * 512), 0x1122334455667788))
    expect("header of the file of kept conversations", head == want, head.hex())
    expect("state sets and checkpoints", m.KEPT == state * 17 and equ["N_CK"] == 16 and sets == "17", sets)
    # Sizes on record: 111,252 tokens gave a file of 3.8 GB (D82), five full ones 21.3 GB.
    expect("size of the file", round(m.kept_bytes(111252, 0) / 1e9, 1) == 3.8 and
           m.kept_bytes(131072, 4) == 5 * 4266180880 + 4 * MIB, m.kept_bytes(111252, 0))
    expect("work memory at 110,000 tokens", m.work(110000, 4) == 28672631600, m.work(110000, 4))

    def h(h, size, mtime):
        return ctypes.c_uint64(ctypes.c_uint64(h * 1000003).value + size).value ^ mtime
    first = h(h(0, 10 ** 10, 1_700_000_001), 777, 1_700_000_002)
    expect("identity of two files", m.identity([(10 ** 10, 1_700_000_001), (777, 1_700_000_002)]) == first)
    scaled = ctypes.c_uint64(h(first, 5, 9) * 1000003).value ^ 0x3f000000       # 0.5 as f32
    expect("identity with an adapter", m.identity([(10 ** 10, 1_700_000_001), (777, 1_700_000_002)], [(5, 9, 0.5)]) == scaled)

    class O:
        context, conversations, tables, no_keep, experts_in_file = 110000, None, "auto", False, False
        reserve, disk = 4 * GIB, 10 ** 12

    class Avx:
        kernels, nodes = "avx", 2

    class Vnni:
        kernels, nodes = "vnni", 1

    def options(**more):
        return type("P", (O,), more)
    # Weights 22.375 GiB, tables 11, reserve 4, conversations 26.70 with four kept, 3.503 each.
    # (RAM, available, machine, options, -c there, then: copied, -P, kept, refused)
    table = [
        ("a server: everything fits, twice as many conversations", 128, 120, Avx, O, True, (True, True, 8, False)),
        ("six conversations leave an eighth free, seven do not", 128, 90, Avx, O, True, (True, True, 6, False)),
        ("the disk holds five conversations twice, not six", 128, 120, Avx, options(disk=40 * 10 ** 9), True, (True, True, 4, False)),
        ("without -c the engine keeps four", 128, 120, Avx, O, False, (True, True, 4, False)),
        ("-P fits to the last GiB", 128, 64.1, Avx, O, True, (True, True, 4, False)),
        ("and not with less", 128, 64, Avx, O, True, (True, False, 4, False)),
        ("experts in the file need the page cache: no -P", 64, 60, Vnni, O, True, (False, False, 4, False)),
        ("a small machine keeps fewer", 64, 50, Vnni, O, True, (False, False, 3, False)),
        ("and one at least", 32, 30, Vnni, O, True, (False, False, 1, False)),
        ("too little for the copy", 64, 20, Avx, O, True, (True, False, 1, True)),
        ("which the experts in the file avoid", 64, 20, Avx, options(experts_in_file=True), True, (False, False, 1, False)),
        ("memory of 1.5 times the weights", 34, 30, Avx, O, True, (True, False, 1, False)),
        ("and less than that", 33, 30, Avx, O, True, (False, False, 1, False)),
        ("-P and the number as asked", 128, 64, Avx, options(tables="copy", conversations=2), True, (True, True, 2, False)),
        ("no -P as asked", 128, 120, Avx, options(tables="file", conversations=16), True, (True, False, 16, False)),
        ("the spare place counts without -k too", 128, 64, Avx, options(no_keep=True), True, (True, False, 4, False)),
        ("shorter conversations", 64, 51, Vnni, options(context=30000), True, (False, False, 5, False)),
    ]
    for what, ram, available, machine, o, has_c, wanted in table:
        c = m.choose_memory(ram * GIB, int(available * GIB), w, o, machine, has_c)
        got = (c.copied, c.tables, c.kept, bool(c.refuse))
        expect(f"memory: {what}: copied, -P, kept, refused", got == wanted, f"{got}, expected {wanted}; {c.why_tables}; {c.why_kept}")
        expect(f"memory: {what}: a warning when it is short", (c.need > available * GIB) <= bool(c.warnings or c.refuse))

    mounts = MOUNTS.replace("@W@", "/x")
    for path, kind in (("/x/models/m", "zfs"), ("/x/models/a b/m", "xfs"), ("/x/modelsother", "ext4")):
        expect(f"filesystem of {path}", m.mount_of(path, mounts)[0] == kind, m.mount_of(path, mounts))
    odd = '/a b/100%/$HOME/"q"\\'
    expect("a path quoted and read back", m.exec_words("ExecStart=/q " + m.quote(odd) + "\n") == ["/q", odd], m.quote(odd))


def plans():
    """The program: what it prints for a machine, and that it changes nothing."""
    with World(model=MODEL) as w:
        w.memory(128, 120, swap=2)
        w.put("linger", "no")
        before = tree(w.home)
        expect("plan: status", w.run("plan") == 0, w.out)
        words = w.words()
        ident = f"{os.path.getsize(w.model) ^ 1_700_000_000:016x}"
        expect("plan: the command line", words[1:] == ["-c", "8", "-k", f"{w.state}/kept-{ident}.bin", "-K", "600", "-F",
               os.path.dirname(words[0]) + "/draft-ids.txt", "-P", "serve", str(w.port), w.model], words)
        expect("plan: the times", "TimeoutStopSec=540\n" in w.out and "TimeoutStartSec=491\n" in w.out, w.out)
        for text in ("Restart=on-failure", "UMask=0077", "StartLimitBurst=4", "StartLimitIntervalSec=600"):
            expect(f"plan: the unit has {text}", text in w.out)
        unit = w.out[w.out.index("[Unit]"):w.out.index("[Service]")]
        expect("plan: the start limit stands in [Unit]", "StartLimitBurst" in unit)
        expect("plan: warns of linger and swap", "linger is off" in w.out and "2.0 GiB of swap" in w.out, w.out)
        expect("plan: changes nothing", tree(w.home) == before and w.did == [], w.did)
        expect("plan is the default", w.run("--model", w.model, "--binary", w.d + "/q4asm") in (0, 3) and "Release" in w.out, w.out)
        expect("a wrong option", w.run("plan", "--port", "0") == 2 and w.run("apply", model=False) == 2, w.out)
        w.memory(128, 40)
        w.run("plan")
        expect("plan: tables on a slow filesystem", "lies on zfs" in w.out and "-P" not in w.words(), w.out)
        # The unit's own memory is given back; what its page cache holds is not counted.
        w.put("sys/fs/cgroup/user.slice/memory.max", str(50 * GIB))
        w.memory(128, 120)
        w.run("plan")
        expect("plan: the limit of the control group", "the control group allows 50.0 GiB" in w.out and "-P" not in w.words(), w.out)

    with World() as w:                          # what else is told, on a small model
        extra = [("blk.0.hc_attn_down.weight", 30, [256, 8]), ("blk.0.hc_odd.weight", 30, [100, 8]),
                 ("blk.3.indexer.q_proj.weight", 30, [2048, 8]), ("blk.0.norm.weight", 30, [256])]
        w.run("plan")
        expect("no word of BF16 without such a matrix", "BF16 matrices" not in w.out)
        gguf(w.model, SMALL + extra)
        w.run("plan")
        expect("BF16 matrices that a conversion helps", re.search(r"\b1 BF16 matrices .*tools/q8_convert\.py", w.out), w.out)
        for cpus, text in (("0 1 | 2", "groups of cpus differ in size (2 and 1)"), ("threads are not pinned", "threads are not pinned")):
            w.put("env", re.sub(r"cpus:.*", "cpus:      " + cpus, ENV.format(ram=128 * 1024)))
            w.run("plan")
            expect(f"plan: warns of cpus {cpus!r}", text in w.out, w.out)
        block = w.d + "/block.gguf"
        gguf(block, [("blk.40.nextn.weight", 8, [1024, 256])], 1_600_000_000)
        gguf(w.d + "/adapter.gguf", [("x.lora_a", 0, [8, 8])])
        vnni = ENV.format(ram=128 * 1024).replace("avx (qdot.s", "vnni (kfile.inc")
        for env, args, spec in ((ENV.format(ram=128 * 1024), ["--draft-block", block], "gain"), (vnni, ["--draft-block", block], None),
                                (ENV.format(ram=128 * 1024), ["--draft-block", block, "--no-draft-ids"], None),
                                (ENV.format(ram=128 * 1024), ["--lora", w.d + "/adapter.gguf"], None),
                                (vnni, ["--spec", "hermes"], "hermes"), (vnni, ["--spec", "0"], "0")):
            w.put("env", env)
            status = w.run("plan", *args)
            expect(f"-s with {args[:2]} on {env.split()[3]}", status == 0 and value(w.words(), "-s") == spec, w.out)
        expect("no draft list", w.run("plan", "--no-draft-ids") == 0 and "-F" not in w.words(), w.out)
        w.run("plan", "--lora-scaled", w.d + "/adapter.gguf", "0.5", "--lora", w.d + "/adapter.gguf", "--threads", "3",
              "--save-requests", "--experts-in-file", "--idle-seconds", "60", "--conversations", "2")
        words = w.words()
        expect("options as asked, in one order", words[1:7] == ["-t", "3", "-c", "2", "-k", words[6]] and words[7:9] == ["-K", "60"]
               and words[11:-3] == ["-L", w.state + "/requests", "-P", "--lora-scaled", w.d + "/adapter.gguf", "0.5", "--lora",
                                    w.d + "/adapter.gguf"] and "Environment=Q4ASM_MEM=file\n" in w.out, words)
        # A split model by its first file.
        for i in (1, 2):
            gguf(w.d + f"/models/s-0000{i}-of-00002.gguf", SMALL[i * 2 - 2:i * 2])
        w.run("plan", "--model", w.d + "/models/s-00001-of-00002.gguf")
        expect("the files of a split model", w.words()[-2:] == [w.d + f"/models/s-0000{i}-of-00002.gguf" for i in (1, 2)], w.out)
        # The files of kept conversations.
        w.run("plan")
        path = value(w.words(), "-k")
        ident = os.path.getsize(w.model) ^ 1_700_000_000
        os.makedirs(w.state)
        head = load(INSTALLER).kept_header(ident)
        for data, text in ((head, "will be read at the next start"), (head[:8] + b"\2" + head[9:], "will not be read"),
                           (head[:48] + b"\0" * 8, "will not be read")):
            with open(path, "wb") as f:
                f.write(data + bytes(8))
            w.run("plan")
            expect(f"a kept file: {text}", text in w.out, w.out)
        w.put("home/.local/state/q4asm/kept-old.bin", "x" * 100)
        w.run("plan")
        expect("a kept file without use is named", "kept-old.bin (0.0 MB, 0 days old) is not used" in w.out, w.out)


# ---- what must be refused, with nothing changed ----

def refusals():
    with World(ram=64, available=60) as w:
        dropin = w.d + "/50-mine.conf"

        def refused(what, text, *words, status=3, **more):
            before, service = tree(w.home), w.service()
            got = w.run("apply", *words, **more)
            if os.path.exists(w.lib + "/.lock"):    # (all that a run leaves that got so far)
                os.remove(w.lib + "/.lock")
                for d in (w.lib, w.home + "/.local/lib", w.home + "/.local"):
                    if d not in before:
                        os.rmdir(d)
            expect(f"refused: {what}: status {status}", got == status, f"{got}: {w.out}")
            expect(f"refused: {what}: the reason", text in w.out, w.out)
            expect(f"refused: {what}: nothing changed", tree(w.home) == before and w.did == [] and
                   w.service().get("pid", 0) == service.get("pid", 0), w.did)
        w.put("proc/4242/comm", "q4asm\n")
        refused("another q4asm", "process 4242")
        shutil.rmtree(w.d + "/proc/4242")
        with socket.socket() as s:
            s.bind(("127.0.0.1", w.port))
            s.listen(1)
            refused("the port is taken", f"port {w.port} of 127.0.0.1 cannot be taken")
        w.put("50-mine.conf", "[Service]\nExecStart=\nExecStart=/other\n")
        w.put("40-env.conf", "[Service]\nEnvironment=A=1\n")
        w.put("dropins", f"{w.d}/40-env.conf {dropin}")
        refused("a drop-in with a command line of its own", "replace its command line, so a new unit would change nothing: " + dropin + ".")
        w.put("dropins", f"{w.d}/40-env.conf")
        w.put("home/.config/systemd/user/q4asm.service.d/60-new.conf", "[Service]\nExecStart=\nExecStart=/other\n")
        refused("a drop-in that systemd has not loaded yet", "/q4asm.service.d/60-new.conf.")
        w.put("home/.config/systemd/user/q4asm.service.d/60-new.conf", "[Service]\nNice=5\n")
        expect("one without a command line", w.run("plan") == 0 and "60-new.conf" in w.out, w.out)
        shutil.rmtree(w.unit + ".d")
        w.put("dropins", f"{w.d}/40-env.conf {w.d}/gone.conf")
        expect("a drop-in moved away and still loaded is not named", w.run("plan") == 0 and "gone.conf" not in w.out, w.out)
        w.put("masked", "")
        refused("a masked unit", "the unit is masked")
        os.remove(w.d + "/masked")
        expect("a drop-in without one does not stop it", w.run("plan") == 0 and "add to it and stay" in w.out, w.out)
        os.remove(w.d + "/dropins")
        w.put("free", str(7 * 10 ** 9))         # one conversation of 110,000 tokens is 3.77 GB, twice
        refused("no disk space", "not enough disk space")
        w.put("free", str(8 * 10 ** 9))
        expect("little disk space is a warning", w.run("plan") == 0 and "disk space is short" in w.out, w.out)
        w.put("free", str(500 * 10 ** 9))
        w.memory(64, 4)
        refused("no memory", "not enough memory")
        expect("no memory, forced", w.run("plan", "--force-memory") == 0 and "not enough memory" in w.out, w.out)
        w.memory(64, 60)
        w.engine("old")
        refused("a binary without env", "does not tell the machine")
        w.engine("refuses")
        refused("files the engine does not take", "is not in the vocabulary", status=4)
        w.engine("changes")
        refused("a draft list that changes while the engine reads", "or a file has changed since the plan was made")
        w.engine("serves")
        w.put("no-manager", "")
        refused("no user manager", "no systemd user manager")
        os.remove(w.d + "/no-manager")
        refused("a long path of -L", "more than 400 bytes", "--save-requests", w.d + "/" + "/".join(["d" * 99] * 4))
        refused("a plan that is another now", "not 0123", "--expect", "0123")
        w.put("bad.gguf", "no model")
        refused("no model file", "not a GGUF version 3 file", "--model", w.d + "/bad.gguf")
        refused("no such file", "No such file", "--model", w.d + "/none.gguf")
        gguf(w.d + "/part.gguf", SMALL[:1])
        refused("a file that is no whole model", "no tensor per_layer_token_embd.weight", "--model", w.d + "/part.gguf")
        w.kept = False
        w.engine("serves")
        refused("-c of a binary without it", "no option -c", "--conversations", "6")
        expect("a binary without -c", w.run("plan") == 0 and "-c" not in w.words(), w.out)
        expect("rollback without a unit before", w.run("rollback") == 3 and w.did == [], w.out)
        expect("status without a service", w.run("status") == 1 and "not installed" in w.out, w.out)

        # A port whose last connections wait in TIME_WAIT: free for the engine, not for a plain bind.
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", w.port))
            s.listen(1)
            client = socket.create_connection(("127.0.0.1", w.port))
            server, _ = s.accept()
            server.close()                      # the side of the port closes first
            client.recv(1)
            client.close()
        plain = socket.socket()
        try:
            plain.bind(("127.0.0.1", w.port))
            expect("the case of TIME_WAIT is one", False, "a plain bind succeeds")
        except OSError:
            pass
        plain.close()
        expect("a port in TIME_WAIT is free", w.run("plan") == 0, w.out)


# ---- installing, changing, going back ----

START = ["daemon-reload", "enable q4asm.service", "reset-failed q4asm.service", "restart q4asm.service"]


def life():
    # A path with a space, % and $ goes through the unit.
    with World(path="models/a b/100% $HOME.gguf") as w:
        expect("first installation", w.run("apply") == 0 and w.did == START, f"{w.did} {w.out}")
        first, s, words = w.bytes(), w.service(), w.words()
        release = os.path.dirname(words[0])
        expect("the process has the model's path", open(f"/proc/{s['pid']}/cmdline").read().split("\0")[-2] == w.model)
        expect("the release", sorted(os.listdir(release)) == ["draft-ids.txt", "q4asm", "q4asm.service"] and
               open(release + "/q4asm.service", "rb").read() == first and os.access(release + "/q4asm", os.X_OK) and
               os.path.dirname(os.path.dirname(release)) == w.lib, release)
        expect("the state directory is private", stat.S_IMODE(os.stat(w.state).st_mode) == 0o700)
        expect("no unit before the first", w.bytes(previous=True) is None and s["enabled"])
        expect("status of a service that answers", w.run("status") == 0 and "answers on port" in w.out, w.out)
        expect("the same again: nothing to do", w.run("apply", "--restart") == 0 and w.did == [] and w.bytes() == first and
               w.service()["pid"] == s["pid"], w.out)
        w.memory(128, 50)
        w.run("plan")
        expect("the memory of the service counts as free", "40.0 GiB that the installed service holds" in w.out and
               "To be had: 90.0 GiB" in w.out, w.out)
        w.memory(128, 120)

        # Another draft list under the same options: a release of its own.
        w.put("ids.txt", "3\n4\n5\n")
        expect("staged without --restart", w.run("apply") == 0 and w.did == [] and w.bytes() == first and
               w.service()["pid"] == s["pid"] and "--restart" in w.out, w.out)
        second = os.path.dirname(w.words()[0])
        expect("a changed draft list is another release", second != release and
               open(second + "/draft-ids.txt").read() == "3\n4\n5\n" and open(release + "/draft-ids.txt").read() == "1\n2\n", second)
        expect("the change", w.run("apply", "--restart") == 0 and w.did == START and w.service()["pid"] != s["pid"], w.out)
        new = w.bytes()
        expect("the unit before is kept", new != first and w.bytes(previous=True) == first)

        # Another run at the same time, and a release that is not what was installed.
        w.put("ids.txt", "6\n")
        with open(w.lib + "/.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            for command in ("apply", "rollback"):
                expect(f"{command} while another run is at work", w.run(command, "--restart") == 3 and w.did == [] and
                       "another run" in w.out and w.bytes() == new, w.out)
        w.put("ids.txt", "1\n2\n")
        os.rename(release + "/draft-ids.txt", w.d + "/kept-ids")
        w.put(os.path.relpath(release, w.d) + "/draft-ids.txt", "1\n")
        expect("a release that was changed", w.run("apply", "--restart") == 3 and w.did == [] and w.bytes() == new and
               "is not what was installed there" in w.out, w.out)
        os.replace(w.d + "/kept-ids", release + "/draft-ids.txt")

        # Back, first without a restart.
        pid = w.service()["pid"]
        expect("rollback without --restart", w.run("rollback") == 0 and w.bytes() == first and w.did == ["daemon-reload"] and
               w.service()["pid"] == pid and "systemctl --user restart" in w.out, w.out)
        expect("and back again, with it", w.run("rollback", "--restart") == 0 and w.bytes() == new and w.did == START, w.out)
        expect("rollback", w.run("rollback", "--restart") == 0 and w.bytes() == first and w.service()["pid"] != pid and
               w.run("status") == 0, w.out)
        before = w.bytes(previous=True)

        # A new server that fails.  The stand-in for systemd refuses the fifth start.
        for mode, more in (("crash", ""), ("dies", ""), ("other", ""), ("serves", "another program")):
            w.engine(mode, "fails " + mode + more)
            if more:
                w.put("exe", "/usr/bin/other")
            pid = w.service()["pid"]
            status = w.run("apply", "--restart")
            if more:                            # the unit before is another program then too
                expect("not the program that was installed", status == 6 and "is /usr/bin/other" in w.out, w.out)
                os.remove(w.d + "/exe")
                expect("the unit before is in place all the same", w.bytes() == first)
                w.systemctl("restart", "q4asm.service")
                continue
            expect(f"a server that fails ({mode}): status", status == 1, f"{status}: {w.out}")
            expect(f"a server that fails ({mode}): the unit before, byte for byte", w.bytes() == first and
                   w.bytes(previous=True) == before)
            expect(f"a server that fails ({mode}): the service before runs", w.service()["pid"] not in (0, pid) and
                   w.run("status") == 0 and w.words() == [] and release in w.out, w.out)
        # Commands that fail.
        w.engine("serves", "commands")
        for command, times, status in (("daemon-reload", 1, 1), ("enable", 1, 1), ("restart", 1, 1), ("restart", 9, 6)):
            w.put("fail", f"{command} {times}")
            got = w.run("apply", "--restart")
            os.remove(w.d + "/fail")
            expect(f"{command} fails {times} times: status {status}, the unit before",
                   got == status and w.bytes() == first, f"{got}: {w.out}")
        w.systemctl("restart", "q4asm.service")
        # No answer while the process lives: reported, not undone.
        w.engine("hang")
        got = w.run("apply", "--restart", "--start-timeout", "2")
        expect("no answer in time: status 5, the new unit stays", got == 5 and w.bytes() not in (first, None) and
               w.service()["pid"] and w.did == START, f"{got}: {w.out}")
        expect("status of a server that does not answer", w.run("status") == 1, w.out)
        expect("the way back from there", w.run("rollback", "--restart") == 0 and w.bytes() == first, w.out)
        w.engine("late")
        expect("a server that takes its time", w.run("apply", "--restart") == 0 and w.did == START, w.out)


def first():
    """A first installation that fails, and units that were written by hand."""
    with World() as w:                          # the first installation fails: nothing is left in use
        w.engine("crash")
        got = w.run("apply")
        expect("a first installation that fails: no unit", got == 1 and w.bytes() is None and not w.service()["enabled"] and
               not w.service()["pid"] and w.service()["loaded"] is None, f"{got}: {w.out}")
        # A unit written by hand, not running, with bytes of its own.
        old = b"[Service]\nExecStart=/bin/true serve 1 \xff\n# no line end"
        os.makedirs(os.path.dirname(w.unit), exist_ok=True)
        with open(w.unit, "wb") as f:
            f.write(old)
        got = w.run("apply")
        expect("a unit written by hand comes back", got == 1 and w.bytes() == old and not w.service()["pid"] and
               not w.service()["enabled"], f"{got}: {w.out}")

    # A unit written by hand that names its program with %h, or starts it through another
    # one: it runs, though the process is not what the first word says.
    for exe in (None, "/usr/bin/other"):
        with World() as w:
            shutil.copy(w.d + "/q4asm", w.d + "/home/q4asm")
            w.by_hand(f"[Service]\nExecStart=%h/q4asm serve {w.port} {w.model}\n")
            old, name = w.bytes(), f"a unit by hand ({exe or '%h'})"
            os.chmod(w.unit, 0o600)
            w.engine("crash")
            if exe:
                w.put("exe", exe)
            got = w.run("apply", "--restart")
            expect(f"{name} comes back and runs", got == 1 and w.bytes() == old and w.service()["pid"] and
                   stat.S_IMODE(os.stat(w.unit).st_mode) == 0o600 and not w.service()["enabled"], f"{got}: {w.out}")
            if exe:
                os.remove(w.d + "/exe")
            w.engine("serves")
            first = w.run("apply", "--restart")
            w.put("ids.txt", "8\n")
            second = w.run("apply", "--restart")
            expect(f"{name}: a copy is left after two changes", (first, second) == (0, 0) and w.bytes(previous=True) != old and
                   old in w.units(), w.out)
            for path in os.listdir(w.lib + "/previous"):
                if open(f"{w.lib}/previous/{path}", "rb").read() == old:
                    expect("which others cannot read", stat.S_IMODE(os.stat(f"{w.lib}/previous/{path}").st_mode) == 0o600)
            w.put("home/.local/lib/q4asm/previous/q4asm.service", old.decode())
            if exe:
                w.put("exe", exe)
            got = w.run("rollback", "--restart")
            expect(f"{name}: rollback to it", got == 0 and w.bytes() == old and w.service()["pid"], f"{got}: {w.out}")

    # Who reads the output goes away while the service starts: that is no failure of it.
    with World() as w:
        w.engine("late")
        line, env = w.line("apply")
        p = subprocess.Popen(line, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=w.d)
        for text in p.stdout:
            if text.startswith("Asking the engine"):
                break
        p.stdout.close()
        said = p.stderr.read()
        expect("output that nobody reads", p.wait() == 0 and w.bytes() is not None and w.service()["pid"], f"{p.returncode}: {said}")


def cut_off():
    """An installer that ends half-way."""
    # A rename that fails, or before or after which the installer is gone (a crash, a power
    # cut): one unit or the other, whole.
    for how in ("fail", "before", "gone"):
        reached = False
        for n in range(1, 9):
            with World() as w:
                w.put("home/.config/systemd/user/q4asm.service", "[Service]\nExecStart=/bin/true\n")
                old = w.bytes()
                w.put("rename", f"{how} {n}")
                status = w.run("apply")
                os.remove(w.d + "/rename")
                now = w.bytes()
                whole = now == old or now is not None and now.startswith(b"# Written by") and now.endswith(b"WantedBy=default.target\n")
                expect(f"rename {n} {how}: a whole unit", whole and "Traceback" not in w.out, f"{status}: {now} {w.out}")
                expect(f"rename {n} {how}: a new unit only with the old one kept", now == old or
                       w.bytes(previous=True) == old)
                expect(f"rename {n} {how}: the next run goes through", w.run("apply", "--restart") == 0, w.out)
                reached = reached or status == 0
            if status == 0:
                break
        expect(f"every rename was tried ({how})", reached and n == 7, n)


def cut_off_back():
    # The same for the way back: neither of the two units is lost.
    for restart in ([], ["--restart"]):
        with World() as w:
            w.by_hand("[Service]\nExecStart=/bin/sleep 600\n")
            hand = w.bytes()
            expect("installed over a unit by hand", w.run("apply", "--restart") == 0, w.out)
            shutil.rmtree(w.lib + "/previous")          # (as if the copies were not there)
            for n in range(1, 6):
                w.put("home/.local/lib/q4asm/previous/q4asm.service", hand.decode())
                now = w.bytes()
                w.put("rename", f"before {n}")
                status = w.run("rollback", *restart)
                os.remove(w.d + "/rename")
                expect(f"rollback {restart}, gone before rename {n}: both units are there", {hand, now} <= set(w.units()), w.out)
                if status != 99:
                    break
                for path in os.listdir(w.lib + "/previous"):
                    os.remove(f"{w.lib}/previous/{path}")
                w.put("home/.config/systemd/user/q4asm.service", now.decode())
            expect(f"rollback {restart}: every rename was tried", status in (0, 5) and n == 5, f"{n} {status}")


def real(binary):
    """The program itself: its answers are read, its options taken, a model without
    metadata refused."""
    binary = os.path.abspath(binary)
    with World(model=MODEL) as w:
        adapter = w.d + "/adapter.gguf"
        gguf(adapter, [("x.lora_a", 0, [8, 8])])
        for words in ([], ["--draft-block", w.model, "--spec", "gain", "--save-requests", "--threads", "2", "--tables", "copy"],
                      ["--spec", "hermes", "--no-draft-ids", "--lora", adapter, "--lora-scaled", adapter, "-0.25"],
                      ["--spec", "code", "--no-keep", "--tables", "file"], ["--spec", "auto"], ["--spec", "0"]):
            expect(f"q4asm takes what `plan {' '.join(words)[:40]}` chose", w.run("plan", *words, binary=binary) == 0, w.out)
            expect("q4asm list gives the weights", "20.0 GiB of them experts; lookup tables 11.0 GiB" in w.out, w.out)
        before = tree(w.home)
        got = w.run("apply", binary=binary)
        expect("q4asm refuses a model without metadata, before anything is changed", got == 4 and tree(w.home) == before and
               "q4asm: " in w.out, f"{got}: {w.out}")
        every = [(f"t{kind}.weight", kind, [512, 3, 2]) for kind in SIZE]
        size = gguf(w.model, every + SMALL)
        listed = subprocess.run([binary, "list", w.model], capture_output=True, text=True)
        m = load(INSTALLER)
        last = [line.split("\t") for line in listed.stdout.splitlines()]
        ends = [int(at) + m.tensor_bytes(int(k), [int(d) for d in dims.split(",")]) for _, k, dims, at in last]
        expect("sizes from `q4asm list`: each tensor ends where the next begins", len(last) == 12 and ends[-1] == size and
               all(0 <= int(b[3]) - e < 32 for e, b in zip(ends, last[1:])), listed.stdout + listed.stderr)


def main():
    global INSTALLER
    if len(sys.argv) > 3 and sys.argv[1] == "--run":
        run_installer(sys.argv[2], sys.argv[3], sys.argv[4:])
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    INSTALLER = os.path.abspath(sys.argv[2] if len(sys.argv) == 3 else INSTALLER)
    start = time.monotonic()
    choices(load(INSTALLER))
    with ThreadPoolExecutor(4) as pool:         # each has machines of its own
        for part in [pool.submit(f) for f in (life, cut_off, refusals, plans, first, cut_off_back)] + [pool.submit(real, sys.argv[1])]:
            part.result()
    got = subprocess.run([INSTALLER, "--help"], capture_output=True, text=True)
    expect("deploy/install --help tells the exit status", got.returncode == 0 and "Exit status:" in got.stdout, got.stderr)
    if failures:
        print(f"T-INSTALL: {failures} of {checks} checks failed")
        sys.exit(1)
    print(f"T-INSTALL: {checks} checks of deploy/install passed: choices, plans, refusals, installing and going back "
          f"with stand-ins for systemd and the engine, and the options and the listing with {os.path.basename(sys.argv[1])} "
          f"({time.monotonic() - start:.0f} s)")


if __name__ == "__main__":
    main()
