#!/bin/sh
# Usage: late-solver.sh N
# The base case gets answers to its first N queries, and then only errors. The
# other processes wait for the first error.

# ESBMC forks its children without exec, so a child and the parent have the same
# arguments. A shell may stand between the child and this script.
child=$PPID
parent=$(ps -o ppid= -p "$child" | tr -d ' ')
while [ "$parent" -gt 1 ] &&
  [ "$(ps -o args= -p "$child")" != "$(ps -o args= -p "$parent")" ]; do
  child=$parent
  parent=$(ps -o ppid= -p "$child" | tr -d ' ')
done
[ "$parent" -gt 1 ] || exit 1

queries=late-solver.$parent
touch "$queries"

# The base case is forked first.
if [ "$child" != "$(ps -A -o ppid=,pid= |
  awk -v p="$parent" '$1 == p { print $2 }' | sort -n | sed -n 1p)" ]; then
  i=0
  while [ "$(wc -l < "$queries")" -le "$1" ] && [ $i -lt 300 ]; do
    i=$((i + 1))
    sleep 0.1
  done
  exec z3 -in
fi

echo >> "$queries"
[ "$(wc -l < "$queries")" -gt "$1" ] || exec z3 -in
while IFS= read -r line; do
  [ "$line" = "(check-sat)" ] && echo '(error "late solver failure")'
done
exit 0
