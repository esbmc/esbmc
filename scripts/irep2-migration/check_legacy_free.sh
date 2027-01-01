#!/usr/bin/env bash
#
# Fail if an IREP2-only directory uses the legacy representation: its types
# (exprt, typet, irept, codet and the classes derived from them), the legacy
# symbolt accessors, or migrate_*. Comments count too.
#
# Usage:
#   check_legacy_free.sh [dir ...]      # default: src/pointer-analysis
#
# Exit codes: 0 = none, 1 = legacy uses found, 2 = usage error.
#
# Tracking issue: esbmc/esbmc#4715
set -uo pipefail

if [ "$#" -eq 0 ]; then
  cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2
  set -- src/pointer-analysis
fi

# get_type and get_value as calls: get_type2() and get_value_set() are IREP2.
# code_assignt is legacy and code_assign2t is not.
legacy='\b(([a-z0-9_]+_)?(exprt|typet)|irept|codet|code_[a-z_]+t|componentt)\b'
legacy+='|\b(get_type|get_value|symbol_expr) *\(|\bmigrate_[a-z_]+'
legacy+='|#include <util/irep/(expr|irep|migrate|std_[a-z]+)\.h>'

grep -rnE --include='*.h' --include='*.cpp' -- "$legacy" "$@"
case $? in
  0)
    echo "error: legacy IREP in an IREP2-only directory (above);" \
      "see docs/roadmap/irep2-migration.md" >&2
    exit 1 ;;
  1) exit 0 ;;
  *) exit 2 ;;
esac
