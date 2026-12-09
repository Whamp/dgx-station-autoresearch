#!/usr/bin/env bash
# Run under: flock -x /tmp/gargantua-rig.lock session2.sh
set -uo pipefail
S="$(dirname "$0")/session.sh"
BIN=/home/will/tmp/engram-prof/ds-base $S s2-base drop cold22k:a cold22k:b cold22k:c cold131k
BIN=/home/will/tmp/engram-prof/ds-wkv $S s2-wkv drop cold22k:a cold22k:b cold22k:c cold131k
BIN=/home/will/tmp/engram-prof/ds-wkv ENV_EXTRA="DS_PROFILE_PREFILL=all" $S s2-wkv-prof drop cold22k:a cold22k:b
"$(dirname "$0")/ear.sh" prefill
