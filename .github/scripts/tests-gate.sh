#!/usr/bin/env bash
# Decide whether the setup and test jobs of loqs-tests.yml passed.
#
# usage: tests-gate.sh <setup> <full|pr|minimal> <unit> <notebooks>
#
# The arguments are the results of the setup job (success, failure,
# cancelled or skipped), setup's mode output (empty when setup failed
# before emitting it), and the results of the unit-tests and
# notebook-tests jobs. Prints one "<job>: <result>" line per job on stdout
# and exits 0 when setup and the unit tests succeeded and the notebook
# tests succeeded (full and pr modes) or were skipped (minimal mode);
# exits 1 otherwise, including when setup did not succeed.
# Exit 2, with nothing on stdout: a bad argument count, or a mode that is
# none of full, pr or minimal after setup succeeded. Reads no environment
# variable, calls no API and writes nothing.
set -euo pipefail

if [ "$#" -ne 4 ]; then
  echo "::error::usage: tests-gate.sh <setup> <full|pr|minimal> <unit> <notebooks>" >&2
  exit 2
fi

setup=$1 mode=$2 unit=$3 notebooks=$4
want_notebooks=""
if [ "$setup" = success ]; then
  case "$mode" in
    full | pr) want_notebooks=success ;;
    minimal) want_notebooks=skipped ;;
    *)
      echo "::error::mode must be full, pr or minimal, not '$mode'" >&2
      exit 2
      ;;
  esac
fi

echo "setup: $setup"
echo "unit-tests: $unit"
echo "notebook-tests: $notebooks"
[ "$setup" = success ] && [ "$unit" = success ] && [ "$notebooks" = "$want_notebooks" ]
