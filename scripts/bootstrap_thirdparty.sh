#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Check out the upstream trees at pinned commits. third_party/ is a build
# dependency; reference/ is read-only source for reading the libraries compared against.
set -euo pipefail
cd "$(dirname "$0")/.."

clone_at() {  # url dir sha
  local url="$1" dir="$2" sha="$3"
  if [[ -d "$dir/.git" ]]; then
    echo "== $dir present, checking out $sha"
  else
    # A directory without .git is a copy, which git cannot clone into; everything
    # here is fetched, so replacing it loses nothing.
    if [[ -d "$dir" ]]; then
      echo "== $dir exists but is not a checkout; replacing"
      rm -rf "$dir"
    fi
    echo "== cloning $url -> $dir"
    git clone --filter=blob:none "$url" "$dir"
  fi
  git -C "$dir" fetch --depth 1 origin "$sha" 2>/dev/null || git -C "$dir" fetch origin
  git -C "$dir" checkout --detach "$sha"
}

# Build dependency, pinned because the CUTLASS API used here is not stable across releases.
clone_at https://github.com/NVIDIA/cutlass.git          third_party/cutlass      6c68991985ca8b09594ac6fd43abbfd5830c4140  # v4.7.0

# Reference only — never linked, never built.
clone_at https://github.com/traveller59/spconv.git      reference/spconv         263d6b47425ef843c82f997b12d8b714013d216c  # v2.3.8
clone_at https://github.com/FindDefinition/cumm.git     reference/cumm           d971d02a0b29b7e6da46186564f37bde77b99dcc
clone_at https://github.com/mit-han-lab/torchsparse.git reference/torchsparse    385f5ce8718fcae93540511b7f5832f4e71fd835  # v2.1.0

echo "done."
