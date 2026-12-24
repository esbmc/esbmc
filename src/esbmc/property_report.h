#ifndef CPROVER_ESBMC_PROPERTY_REPORT_H
#define CPROVER_ESBMC_PROPERTY_REPORT_H

#include <goto-programs/property_verdict.h>

#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

/// One line of the property report: a verdict together with everything needed
/// to order and print it.
struct property_rowt
{
  std::string id;
  std::string file;
  std::string function;
  std::string description;
  std::string note;
  std::string property_class;
  unsigned line = 0;
  unsigned column = 0;
  unsigned instruction = 0;
  expr2tc condition;
  expr2tc pointer;
  bool library = false;
  /// An assertion --claim removed: it takes part in numbering, not in output.
  bool unselected = false;
  property_verdictt verdict = property_verdictt::NotChecked;
};

/// How many properties reached each verdict, and how wide the id and line
/// columns must be to line the rows up.
struct property_countst
{
  size_t passed = 0;
  size_t failed = 0;
  size_t unknown = 0;
  size_t not_checked = 0;
  /// Rows --report-unreached-claims added, also counted as passed.
  size_t unreached = 0;
  size_t id_width = 0;
  size_t line_width = 0;

  /// Whether any property reached a verdict at all.
  bool anything_decided() const
  {
    return passed > 0 || failed > 0 || unknown > 0;
  }
};

property_countst count_properties(const std::vector<property_rowt> &rows);

/// The note on a claim no path reached within the bound. It holds vacuously,
/// so it is recorded as passed, but the run never tested it (#7503).
extern const char *const unreached_claim_note;

/// Fixed-width label for a verdict, e.g. "PASSED", "NOT CHECKED".
const char *verdict_label(property_verdictt);

class goto_functionst;

/// Source files whose assertions come from a hidden function body, i.e. from
/// one of ESBMC's own operational models rather than the user's code.
std::set<std::string>
collect_library_assertion_files(const goto_functionst &goto_functions);

/// Orders \p verdicts by source position -- the table itself is keyed on the
/// property description, which sorts alphabetically -- and gives each row a
/// stable id of the form <function>.<class>.<n>, numbered per function and
/// property class in source order.
///
/// Files in \p library_files sort last, so ESBMC's own operational models do
/// not push the user's code to the bottom of the report; their absolute paths
/// would otherwise sort ahead of a relative one.
///
/// The id is a handle for reading and diffing reports, and is not the number
/// --claim takes: that one counts GOTO assert instructions in function_map
/// order (goto-programs/set_claims.cpp), a different sequence from the source
/// order used here. The assertions --claim removed are numbered like the rest,
/// so a selected claim keeps the id it has in a full run.
/// \p render_condition prints the condition of an assertion whose row would
/// otherwise read the same as another's; without it such rows stay identical.
std::vector<property_rowt> build_property_rows(
  const std::map<std::string, property_resultt> &verdicts,
  const std::set<std::string> &library_files,
  const std::function<std::string(const expr2tc &)> &render_condition = {});

#endif
