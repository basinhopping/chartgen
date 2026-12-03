#!/usr/bin/env bash
# Vendor the chart library into the static directory, so the demo renders with
# no network.
#
# The page tries /static/vendor/ first and falls back to the CDN. Running this
# once removes the room's wifi from the list of things that can break the
# presentation. Run it on a machine that does have a network, then the files
# travel with the repo.
#
#   bash scripts/fetch_vendor.sh
#
# Re-running is safe: each file is fetched to a temporary name and only moved
# into place once it has downloaded and looks like JavaScript, so a failed
# download cannot replace a working file with a half one or an error page.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$HERE/src/chartgen/demo/static/vendor"
mkdir -p "$DEST"

# Pinned. An unpinned CDN URL can serve a new major version between the
# rehearsal and the talk, and vega-embed's API is the kind that changes.
declare -A FILES=(
  ["vega.min.js"]="https://cdn.jsdelivr.net/npm/vega@5.30.0/build/vega.min.js"
  ["vega-lite.min.js"]="https://cdn.jsdelivr.net/npm/vega-lite@5.21.0/build/vega-lite.min.js"
  ["vega-embed.min.js"]="https://cdn.jsdelivr.net/npm/vega-embed@6.26.0/build/vega-embed.min.js"
)

#: Smallest plausible size for each, as a sanity floor. A CDN error page or an
#: HTML captive-portal redirect is a few hundred bytes and would otherwise sit
#: in the vendor directory looking like a successful download.
MIN_BYTES=20000

fail=0
for name in "${!FILES[@]}"; do
  url="${FILES[$name]}"
  tmp="$DEST/.$name.part"
  printf '  %-22s ' "$name"
  if ! curl -fsSL --max-time 120 -o "$tmp" "$url"; then
    echo "FAILED to download"
    rm -f "$tmp"
    fail=1
    continue
  fi
  size=$(wc -c < "$tmp")
  if [ "$size" -lt "$MIN_BYTES" ]; then
    echo "too small ($size bytes), not JavaScript; left out"
    rm -f "$tmp"
    fail=1
    continue
  fi
  if head -c 200 "$tmp" | grep -qi "<!doctype\|<html"; then
    echo "got HTML rather than JavaScript; left out"
    rm -f "$tmp"
    fail=1
    continue
  fi
  mv "$tmp" "$DEST/$name"
  echo "ok ($(( size / 1024 )) KB)"
done

echo
if [ "$fail" -eq 0 ]; then
  echo "vendored into $DEST"
  echo "the demo page will now render charts with no network"
else
  echo "one or more files did not download. The page still works and falls"
  echo "back to the CDN, which means the demo needs a network to draw charts."
  exit 1
fi
