#!/bin/sh
while IFS= read -r line; do
  [ "$line" = "(check-sat)" ] && echo '(error "fake solver failure")'
done
exit 0
