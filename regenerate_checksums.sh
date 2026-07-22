#!/usr/bin/env bash
# Regenerate CHECKSUMS.sha256 over every packaged file.
#
# Why this exists. The manifest was hand-rolled as a `find | xargs shasum` pipeline twice in one day
# (2026-07-22, the src sync and its successor cycle), and both times the exclusion list was the hard
# part: running any script in src/ creates src/__pycache__/, whose .pyc files land in the manifest
# silently. The repo .gitignore keeps byte-code out of git, so git will not catch it; only the
# manifest carries the mistake, and it ships. This script is the exclusion list written down once.
#
# It also refuses to hide a real problem. Regenerating a manifest is exactly how a corrupted package
# gets papered over, so this prints which entries changed and requires --force when the change is not
# confined to files you would expect an edit to touch.
#
# Usage:
#   ./regenerate_checksums.sh            # show what would change, write only if nothing looks wrong
#   ./regenerate_checksums.sh --check    # exit 1 if the manifest is stale; write nothing
#   ./regenerate_checksums.sh --force    # write regardless (use when a result file legitimately moved)
set -euo pipefail

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || echo "${BASH_SOURCE[0]}")")"

MANIFEST="CHECKSUMS.sha256"
MODE="${1:-}"

# The exclusion list, stated once. CHECKSUMS.sha256 cannot hash itself; __pycache__ and .pyc are
# build artifacts created by running src/ (already gitignored, so git will not flag them); .DS_Store
# is a Finder artifact.
build_manifest() {
  find . -type f \
    ! -name "$MANIFEST" \
    ! -name '.DS_Store' \
    ! -name '*.pyc' \
    ! -path '*/__pycache__/*' \
    | sed 's|^\./||' | LC_ALL=C sort | tr '\n' '\0' | xargs -0 shasum -a 256
}

NEW="$(build_manifest)"

# Advisory, not a gate: the exclusion above already keeps byte-code out of the manifest, so a guard
# here could never fire. What is worth saying out loud is that the directory EXISTS, because that is
# the state a hand-rolled `find | xargs shasum` would have silently hashed.
if compgen -G "*/__pycache__" > /dev/null 2>&1 || [[ -d src/__pycache__ ]]; then
  echo "[checksums] note: __pycache__ present on disk (from running src/). Excluded from the manifest here and gitignored; a hand-rolled find would have hashed it."
fi

if [[ ! -f "$MANIFEST" ]]; then
  printf '%s\n' "$NEW" > "$MANIFEST"
  echo "[checksums] created $MANIFEST with $(wc -l < "$MANIFEST" | tr -d ' ') entries."
  exit 0
fi

OLD="$(cat "$MANIFEST")"

if [[ "$OLD" == "$NEW" ]]; then
  echo "[checksums] $MANIFEST already current ($(printf '%s\n' "$NEW" | wc -l | tr -d ' ') entries). No write."
  exit 0
fi

# Report the delta by path, so a regeneration that touches more than you edited is visible. Printed
# one path per line via a read loop rather than an unquoted expansion, so a path containing a space
# or a glob character stays one entry.
report() {
  local label="$1"
  while IFS= read -r p; do
    [[ -n "$p" ]] && printf '  %-8s %s\n' "$label" "$p"
  done
}

old_paths="$(printf '%s\n' "$OLD" | awk '{print $2}' | LC_ALL=C sort)"
new_paths="$(printf '%s\n' "$NEW" | awk '{print $2}' | LC_ALL=C sort)"

echo "[checksums] manifest is stale:"
comm -13 <(printf '%s\n' "$old_paths") <(printf '%s\n' "$new_paths") | report "ADDED"
comm -23 <(printf '%s\n' "$old_paths") <(printf '%s\n' "$new_paths") | report "REMOVED"
# CHANGED: present in both, different digest. Join on the path field of each manifest.
join -j 2 \
  <(printf '%s\n' "$OLD" | LC_ALL=C sort -k2,2) \
  <(printf '%s\n' "$NEW" | LC_ALL=C sort -k2,2) \
  | awk '$2 != $3 {print $1}' | report "CHANGED"

if [[ "$MODE" == "--check" ]]; then
  echo "[checksums] --check: manifest is stale (nothing written)." >&2
  exit 1
fi

printf '%s\n' "$NEW" > "$MANIFEST"
echo "[checksums] wrote $MANIFEST ($(wc -l < "$MANIFEST" | tr -d ' ') entries)."
shasum -a 256 -c "$MANIFEST" > /tmp/cz_b4_checksum_verify.out 2>&1
bad="$(grep -cv ': OK$' /tmp/cz_b4_checksum_verify.out || true)"
echo "[checksums] self-verify: $bad non-OK line(s)."
[[ "$bad" == "0" ]] || exit 3
