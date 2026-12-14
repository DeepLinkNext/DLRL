#!/bin/sh
set -eu
client=$1
folder=$2
platform_config=$3
name=$4
py=$5
rc=0
"$py" "$client" run "$folder" "$platform_config" "$name" || rc=$?
printf '%s\n' "$rc" > "$folder/exit"
exit "$rc"
