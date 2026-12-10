#!/usr/bin/env bash
# Sample host memory pressure and the server's non-sleeping threads every 0.2 s.
# Usage: sample_host.sh PID OUTFILE. Stops when PID exits.
# Each line: unix time, MemAvailable kB, Dirty kB, Writeback kB, allocstall total, then
# every running (R) or disk-waiting (D) thread as state:comm:wchan, then the engine thread's
# user and system CPU time in clock ticks as cpu:utime:stime.
set -u
PID=$1; OUT=$2
while kill -0 "$PID" 2>/dev/null; do
  now=$(date +%s.%N)
  mem=$(awk '/^MemAvailable:/{a=$2} /^Dirty:/{d=$2} /^Writeback:/{w=$2} END{print a, d, w}' /proc/meminfo)
  stall=$(awk '/^allocstall_/{s+=$2} END{print s+0}' /proc/vmstat)
  threads=""
  for t in /proc/"$PID"/task/*; do
    st=$(awk '{print $3}' "$t/stat" 2>/dev/null) || continue
    case "$st" in R|D) threads+=" $st:$(cat "$t/comm" 2>/dev/null | tr ' ' _):$(cat "$t/wchan" 2>/dev/null)";; esac
    if [ "$(cat "$t/comm" 2>/dev/null)" = ds-engine-core ]; then
      threads+=" cpu:$(awk '{print $14 ":" $15}' "$t/stat" 2>/dev/null)"
    fi
  done
  echo "$now $mem $stall$threads" >> "$OUT"
  sleep 0.2
done
