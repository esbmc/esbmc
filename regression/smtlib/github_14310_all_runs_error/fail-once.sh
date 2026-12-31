#!/bin/sh

if mkdir .solver-failed-once 2>/dev/null; then
  while IFS= read -r line; do
    [ "$line" = "(check-sat)" ] && exit 1
  done
else
  while IFS= read -r line; do
    [ "$line" = "(check-sat)" ] && echo unsat
  done
fi
