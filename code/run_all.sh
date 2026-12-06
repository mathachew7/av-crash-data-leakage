#!/usr/bin/env bash
# Reproduce every result of the SGO report-version and co-reporter audit.
# Usage: code/run_all.sh   (needs the packages in requirements.txt; set PYTHON to choose an interpreter)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
export PYTHONHASHSEED=0 MPLBACKEND=Agg
# Tree models use one OpenMP thread so floating-point sums run in a fixed order (byte-identical reruns).
export OMP_NUM_THREADS=1
echo "== unit tests";               "$PY" -m pytest -q -p no:cacheprovider tests ../tests
echo "== P0 files";                 "$PY" p0_files.py
echo "== P2 population gate";       "$PY" p2_gate.py
echo "== P3 config freeze";         "$PY" p3_freeze.py
echo "== P4 RQ1";                   "$PY" p4_rq1.py
echo "== P5 validity gate";         "$PY" p5_validity.py
echo "== P6 RQ2";                   "$PY" p6_rq2.py
echo "== P7 RQ3 and band";          "$PY" p7_rq3.py
echo "== P8 secondary";             "$PY" p8_secondary.py
echo "== P9 figures";               "$PY" figures.py
echo "== round 2";                  "$PY" round2.py
echo "== round 3 (config_r3.json)"; "$PY" round3.py
echo "== round 3 post-hoc check";   "$PY" r3_posthoc.py
echo "== round 3 narrative check";  "$PY" r3_narrative_check.py
echo "== round 3 figure";           "$PY" fig_r3.py
echo "== round 4 (config_r4.json)"; "$PY" round4.py
echo "== round 5 (config_r5.json, config_r5_public.json)"; "$PY" round5.py
echo "done"
