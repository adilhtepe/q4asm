#!/usr/bin/env python3
"""T-IO: what the engine writes to standard output arrives whole, or the run fails loudly.

The output goes through a buffer of 64 KiB (out_flush), past the buffer for a piece of
64 KiB or more (out_bytes), and past it for results (write_all). Each of the three must
write all of its bytes: go on after a write that took a part of them, make a write again
that a signal interrupted, and when a write fails end the program with the message
"q4asm: cannot write to standard output" on standard error and exit status 1. A short
output with exit status 0 is the fault this check is for.

The commands need no model: `test-exp` (72,004 bytes through write_all; T-EXP checks
their values, here every run must deliver the bytes of the plain run) and `list` over
four GGUF files written here, whose listing the test forms from what it wrote:
  one    a single tensor: the buffer is written once, when the program ends
  many   3,000 tensors: the buffer is written twice on the way
  long   a tensor whose name has 200,000 bytes, then two more: the direct write
  fault  a second tensor whose data lies outside the file: the program ends with a
         message while the line of the first tensor is in the buffer

Cases, for every binary:
  whole   to a pipe that is read: the bytes expected, exit status 0 (fault: the first
          line, one message, status 1).
  full    to /dev/full, where every write fails (ENOSPC): status 1 and the message; for
          fault the message and then the one of the fault.
  closed  to a pipe whose reader is gone. With SIGPIPE ignored the write fails (EPIPE):
          status 1 and the message. With SIGPIPE as a shell leaves it: not status 0.
  short   to a pipe of one page that nobody reads yet. When the program waits in its
          write, it is stopped and continued (SIGSTOP, SIGCONT): the write returns with
          the part the pipe took. Then the pipe is read: the bytes expected, status 0.
  again   only where strace is installed and may trace: every second write, the first
          among them, fails with EINTR without writing (strace -e inject): the bytes
          expected, status 0. Left out with a line that says so otherwise.

Usage: io_check.py <q4asm> [<second q4asm> ...]   (every binary is checked the same way)
"""
import fcntl
import os
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time

MESSAGE = b"q4asm: cannot write to standard output\n"
TIMEOUT = 120
F_SETPIPE_SZ = getattr(fcntl, "F_SETPIPE_SZ", 1031)
INJECT = ["-e", "trace=write", "-e", "inject=write:error=EINTR:when=1+2"]


def gguf(path, names, lost=False):
    """Writes a GGUF file of F32 tensors with one element each, 32 bytes apart, and
    returns the listing `q4asm list` owes for it: name, type, dimensions, file offset.
    lost: the last tensor gets an offset beyond the end of the file and no line."""
    infos = b""
    for i, name in enumerate(names):
        offset = 32 * i if not (lost and i == len(names) - 1) else 32 * 1000
        infos += struct.pack("<Q", len(name)) + name + struct.pack("<IQIQ", 1, 1, 0, offset)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(names), 0) + infos
    head += b"\0" * (-len(head) % 32)
    with open(path, "wb") as f:
        f.write(head + b"\0" * (32 * len(names)))
    listed = names[:-1] if lost else names
    return b"".join(name + b"\t0\t1\t%d\n" % (len(head) + 32 * i) for i, name in enumerate(listed))


def state(pid):
    """The state letter of a process (S: it sleeps, T: it is stopped), or '' when gone."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            return f.read().rsplit(b")", 1)[1].split()[0].decode()
    except (OSError, IndexError):
        return ""


def read_all(fd):
    out = b""
    while select.select([fd], [], [], TIMEOUT)[0]:
        chunk = os.read(fd, 1 << 16)
        if not chunk:
            break
        out += chunk
    return out


def short(command):
    """Runs the command into a pipe of one page, stops and continues it once it waits in
    a write, then reads. -> (status, stdout, stderr, whether it was caught waiting)."""
    r, w = os.pipe()
    try:
        fcntl.fcntl(w, F_SETPIPE_SZ, 1)             # the kernel makes it one page
    except OSError:
        pass                                        # then the pipe is as it comes: 64 KiB
    with tempfile.TemporaryFile() as err:
        process = subprocess.Popen(command, stdout=w, stderr=err)
        os.close(w)
        try:
            waiting, last, same, end = False, -1, 0, time.monotonic() + TIMEOUT
            while process.poll() is None and time.monotonic() < end:
                filled = struct.unpack("i", fcntl.ioctl(r, termios.FIONREAD, b"\0" * 4))[0]
                same = same + 1 if filled > 0 and filled == last and state(process.pid) == "S" else 0
                if same == 5:                       # bytes in the pipe, no more come, it sleeps
                    waiting = True
                    break
                last = filled
                time.sleep(0.01)
            if waiting:
                os.kill(process.pid, signal.SIGSTOP)
                while state(process.pid) not in ("T", "t", "") and time.monotonic() < end:
                    time.sleep(0.01)
                os.kill(process.pid, signal.SIGCONT)
            out = read_all(r)
            status = process.wait(timeout=TIMEOUT)
        finally:
            os.close(r)
            if process.poll() is None:
                process.kill()
                process.wait()
        err.seek(0)
        return status, out, err.read(), waiting


def closed(command, ignore):
    """Runs the command with a pipe as standard output whose reading end is closed."""
    r, w = os.pipe()
    os.close(r)
    action = signal.SIG_IGN if ignore else signal.SIG_DFL
    try:
        return subprocess.run(command, stdout=w, stderr=subprocess.PIPE, timeout=TIMEOUT,
                              restore_signals=False,
                              preexec_fn=lambda: signal.signal(signal.SIGPIPE, action))
    finally:
        os.close(w)


def can_inject(tmp):
    """Whether strace is here and makes a write of a program fail on request."""
    if not shutil.which("strace"):
        return False
    log = os.path.join(tmp, "probe.log")
    try:
        subprocess.run(["strace", "-o", log, *INJECT, "sh", "-c", "echo probe"],
                       capture_output=True, timeout=TIMEOUT)
        with open(log, "rb") as f:
            return b"INJECTED" in f.read()
    except (OSError, subprocess.SubprocessError):
        return False


def main():
    binaries = sys.argv[1:]
    if not binaries:
        sys.exit(__doc__)
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        files, want = {}, {}
        for key, names in (("one", [b"only.weight"]),
                           ("many", [b"blk.%d.attn_q.weight.of.the.check" % i for i in range(3000)]),
                           ("long", [b"n" * 200000, b"after.the.long.name", b"last"]),
                           ("fault", [b"in.the.file", b"outside.the.file"])):
            files[key] = os.path.join(tmp, key + ".gguf")
            want[key] = gguf(files[key], names, lost=key == "fault")
        assert len(want["one"]) < 65536 < len(want["many"]) / 2
        inject = can_inject(tmp)
        if not inject:
            print("T-IO: no strace that may trace here: the case of an interrupted write (again) is left out")
        for binary in binaries:
            cases, bad = 0, 0

            def expect(case, ok, detail):
                nonlocal cases, bad
                cases += 1
                if not ok:
                    bad += 1
                    print(f"T-IO: {binary}: {case}: {detail}")

            def told(run):
                return f"status {run.returncode}, stderr {run.stderr[:100]!r}"

            # whole
            commands = {key: [binary, "list", files[key]] for key in files}
            commands["exp"] = [binary, "test-exp"]
            run = subprocess.run(commands["exp"], capture_output=True, timeout=TIMEOUT)
            want["exp"] = run.stdout
            expect("whole exp", run.returncode == 0 and len(run.stdout) == 72004 and not run.stderr,
                   f"{len(run.stdout)} bytes, not 72004, {told(run)}")
            for key in ("one", "many", "long"):
                run = subprocess.run(commands[key], capture_output=True, timeout=TIMEOUT)
                expect(f"whole {key}", run.returncode == 0 and run.stdout == want[key] and not run.stderr,
                       f"{len(run.stdout)} bytes of {len(want[key])} as expected: {run.stdout == want[key]}, {told(run)}")
            run = subprocess.run(commands["fault"], capture_output=True, timeout=TIMEOUT)
            fault = run.stderr
            expect("whole fault", run.returncode == 1 and run.stdout == want["fault"]
                   and fault.startswith(b"q4asm: ") and fault.count(b"\n") == 1 and fault != MESSAGE,
                   f"stdout {run.stdout[:60]!r}, {told(run)}")

            # full
            for key in ("exp", "one", "many", "long", "fault"):
                with open("/dev/full", "wb") as full:
                    run = subprocess.run(commands[key], stdout=full, stderr=subprocess.PIPE, timeout=TIMEOUT)
                owed = MESSAGE + fault if key == "fault" else MESSAGE
                expect(f"full {key}", run.returncode == 1 and run.stderr == owed, told(run))

            # closed
            for key in ("exp", "one", "many", "long"):
                run = closed(commands[key], True)
                expect(f"closed {key}, SIGPIPE ignored", run.returncode == 1 and run.stderr == MESSAGE, told(run))
                run = closed(commands[key], False)
                expect(f"closed {key}", run.returncode == -signal.SIGPIPE
                       or (run.returncode == 1 and run.stderr == MESSAGE), told(run))

            # short
            for key in ("exp", "many", "long"):
                status, out, err, waiting = short(commands[key])
                expect(f"short {key}", status == 0 and out == want[key] and not err and waiting,
                       f"{len(out)} bytes of {len(want[key])} as expected: {out == want[key]}, status {status}, "
                       f"stderr {err[:100]!r}, caught waiting in a write: {waiting}")

            # again
            if inject:
                for key in ("exp", "one", "many", "long"):
                    log = os.path.join(tmp, "strace.log")
                    run = subprocess.run(["strace", "-o", log, *INJECT, *commands[key]],
                                         capture_output=True, timeout=TIMEOUT)
                    with open(log, "rb") as f:
                        injected = f.read().count(b"INJECTED")
                    expect(f"again {key}", run.returncode == 0 and run.stdout == want[key] and injected > 0,
                           f"{len(run.stdout)} bytes of {len(want[key])} as expected: {run.stdout == want[key]}, "
                           f"{injected} writes interrupted, {told(run)}")
            failures += bad
            print(f"T-IO: {binary}: {cases - bad}/{cases} cases as expected"
                  + ("" if inject else " (without the interrupted write)"))
    sys.exit(1 if failures else 0)


main()
