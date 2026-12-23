#!/usr/bin/env bash
# scrub_check.sh — fail if tracked files contain personal/private leakage.
#
# Two layers:
#   1. Generic patterns any public checkout can verify: absolute home paths
#      ('/Users/') and personal email domains ('@gmail'). GitHub's no-reply
#      addresses contain neither, so they pass.
#   2. Optional maintainer-local denylist: a `.scrub-denylist` file at the repo
#      root (gitignored — never committed), one case-insensitive term per line.
#      Lets a maintainer scan for terms that must never ship without publishing
#      the terms themselves. Absent in CI, where only layer 1 runs.
#
# Scans TRACKED files only (git ls-files) — untracked local artifacts are not
# shipped. Exit 0 = clean, exit 1 = at least one hit.

set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

# NUL-safe tracked-file list; exclude the denylist itself defensively (it is
# gitignored, so it should never be tracked in the first place).
files=()
while IFS= read -r -d '' f; do
  [ "$f" = ".scrub-denylist" ] && continue
  files+=("$f")
done < <(git ls-files -z)

# Layer 1 leaves this script out, because its own pattern list would flag itself.
# Layer 2 scans it like any other file, so a private term can't hide in here.
generic_files=()
for f in "${files[@]}"; do
  [ "$f" = "scripts/scrub_check.sh" ] || generic_files+=("$f")
done

# Matching lines, then matching file names: a private term in a path is as public
# as one in a file. Usage: scan <extra grep flag or ""> <term> <file>...
scan() {
  local flag="$1" term="$2"
  shift 2
  grep "-nHIF$flag" -- "$term" "$@" 2>/dev/null || true
  printf '%s\n' "$@" | grep "-F$flag" -- "$term" | sed 's/$/ (file name)/' || true
}

status=0

# --- Layer 1: generic leak patterns (fixed strings, case-sensitive) ---------
generic_patterns=(
  '/Users/'
  '@gmail'
)

for pat in "${generic_patterns[@]}"; do
  hits="$(scan "" "$pat" "${generic_files[@]}")"
  if [ -n "$hits" ]; then
    echo "[scrub] generic pattern '$pat' found in tracked files:"
    printf '%s\n' "$hits" | sed 's/^/  /'
    status=1
  fi
done

# --- Layer 2: maintainer-local denylist (fixed strings, case-insensitive) ---
if [ -f .scrub-denylist ]; then
  while IFS= read -r term || [ -n "$term" ]; do
    term="${term%$'\r'}"
    case "$term" in '' | '#'*) continue ;; esac
    hits="$(scan i "$term" "${files[@]}")"
    if [ -n "$hits" ]; then
      echo "[scrub] denylist term '$term' found in tracked files:"
      printf '%s\n' "$hits" | sed 's/^/  /'
      status=1
    fi
  done <.scrub-denylist
else
  echo "[scrub] no .scrub-denylist at repo root — running generic layer only."
fi

if [ "$status" -eq 0 ]; then
  echo "[scrub] clean — no leak patterns in tracked files."
else
  echo "[scrub] FAILED — scrub the hits above before publishing." >&2
fi
exit "$status"
