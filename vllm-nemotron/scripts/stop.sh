#!/usr/bin/env bash
# usage: stop.sh <name>   -- stop a server started by serve.sh (kills its whole process group)
HERE=$(cd "$(dirname "$0")/.." && pwd)
PID=$(cat "$HERE/logs/$1.pid" 2>/dev/null) || exit 0
kill -- -"$PID" 2>/dev/null || kill "$PID" 2>/dev/null
sleep 5; kill -9 -- -"$PID" 2>/dev/null || true
rm -f "$HERE/logs/$1.pid"
