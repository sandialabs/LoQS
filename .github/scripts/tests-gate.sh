#!/usr/bin/env bash
# Decide whether the test jobs of loqs-tests.yml passed.
#
# usage: tests-gate.sh <full|minimal> <unit> <notebooks> <scripts>
#
# The last three arguments are the results of the unit-tests,
# notebook-tests and ci-script-tests jobs (success, failure, cancelled or
# skipped). Prints one "<job>: <result>" line per job on stdout and exits 0
# when the unit and script tests succeeded and the notebook tests
# succeeded (full mode) or were skipped (minimal mode); exits 1 otherwise.
# Exit 2, with nothing on stdout: a bad mode or argument count. Reads no
# environment variable, calls no API and writes nothing.
set -euo pipefail

if [ "$#" -ne 4 ]; then
  echo "::error::usage: tests-gate.sh <full|minimal> <unit> <notebooks> <scripts>" >&2
  exit 2
fi

mode=$1 unit=$2 notebooks=$3 scripts=$4
case "$mode" in
  full) want_notebooks=success ;;
  minimal) want_notebooks=skipped ;;
  *)
    echo "::error::mode must be full or minimal, not '$mode'" >&2
    exit 2
    ;;
esac

echo "unit-tests: $unit"
echo "notebook-tests: $notebooks"
echo "ci-script-tests: $scripts"
[ "$unit" = success ] && [ "$scripts" = success ] && [ "$notebooks" = "$want_notebooks" ]
