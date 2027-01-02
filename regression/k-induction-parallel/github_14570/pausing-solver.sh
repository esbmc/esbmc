#!/bin/sh
# Usage: pausing-solver.sh [kill-forward]
# Stops the parent ESBMC until its three children have exited, the base case
# last, so that all results are in the pipe before the parent reads one.
# kill-forward kills the forward condition before it sends its result.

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

# The pids of the parent's children whose process state matches $1, in the
# order they were forked: base case, forward condition, inductive step.
children()
{
  ps -A -o ppid=,pid=,stat= |
    awk -v p="$parent" -v s="$1" '$1 == p && $3 ~ s { print $2 }' | sort -n
}

# Waits up to 30 s for $2 children in state $1.
wait_children()
{
  i=0
  while [ "$(children "$1" | wc -l)" -lt "$2" ] && [ $i -lt 300 ]; do
    i=$((i + 1))
    sleep 0.1
  done
}

wait_children . 3
kill -STOP "$parent"

if [ "$child" = "$(children . | sed -n 1p)" ]; then
  wait_children '^Z' 2
  (
    wait_children '^Z' 3
    kill -CONT "$parent"
  ) < /dev/null > /dev/null 2>&1 &
elif [ "$1" = kill-forward ] && [ "$child" = "$(children . | sed -n 2p)" ]; then
  kill -KILL "$child"
fi

exec z3 -in
