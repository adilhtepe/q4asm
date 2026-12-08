#!/bin/bash
# Pack the sources into snapshots/src-<time>-<label>.tgz.  Run it before an edit made by a
# script, so that work since the last commit survives a script that goes wrong.  (Not
# under build/, which `make clean` removes.)
cd "$(dirname "$0")/.." && mkdir -p snapshots &&
tar czf snapshots/src-$(date +%m%d-%H%M%S)-${1:-x}.tgz src docs tests tools Makefile deploy CLAUDE.md SPEC.md &&
ls -la snapshots | tail -1
