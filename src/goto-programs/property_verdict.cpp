#include <goto-programs/goto_functions.h>
#include <goto-programs/property_verdict.h>
#include <util/config/options.h>
#include <util/base/prefix.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>

property_verdict_tablet goto_functionst::property_verdicts;
std::unordered_set<std::string> goto_functionst::reached_claims;
std::mutex goto_functionst::reached_claims_mutex;
property_verdict_tablet goto_functionst::reported_verdicts;
std::map<std::string, property_resultt> goto_functionst::unselected_claims;

static property_locationt
property_location(const locationt &location, const std::string &description)
{
  property_locationt loc;
  loc.file = location.get_file().as_string();
  loc.function = location.get_function().as_string();
  loc.description = description;
  loc.line = atoi(location.get_line().c_str());
  loc.column = atoi(location.get_column().c_str());
  return loc;
}

// clear_verified_claims_in_goto turns a checked ASSERT into a SKIP or an OTHER
// in place, keeping its location and number, so a later instance of the claim
// must key the same way off it.
static bool
is_own_assertion(const goto_programt::instructiont &pc, const std::string &desc)
{
  if (!pc.is_assert() && !pc.is_skip() && !pc.is_other())
    return false;
  const std::string comment = id2string(pc.location.comment());
  // A cleared ASSERT has lost the guard an uncommented assertion is described
  // by, so match the prefix. No other claim symex raises starts with it.
  return desc == comment ||
         (comment.empty() && has_prefix(desc, uncommented_assertion_prefix));
}

property_locationt property_location(
  const goto_programt::instructiont &pc,
  const std::string &description,
  const expr2tc &pointer)
{
  property_locationt loc = property_location(pc.location, description);
  loc.pointer = pointer;
  if (is_own_assertion(pc, description))
  {
    loc.instruction = pc.location_number;
    loc.copy_group = pc.copy_group;
    if (pc.is_assert())
      loc.condition = pc.guard;
  }
  return loc;
}

std::string property_key(
  const goto_programt::instructiont &pc,
  const std::string &description,
  const expr2tc &pointer)
{
  const std::string key = description + " at " + pc.location.as_string();
  if (!is_nil_expr(pointer))
    return key + "\t*" + std::to_string(pointer->crc());
  // The node's address, not its location_number: --bidirectional inserts an
  // ASSERT mid-run and renumbers the program, but no instruction moves.
  const auto *own = pc.restates ? pc.restates : &pc;
  return is_own_assertion(pc, description)
           ? key + "\t@" + std::to_string(reinterpret_cast<std::uintptr_t>(own))
           : key;
}

void property_verdict_tablet::record(
  const std::string &property,
  property_verdictt verdict,
  const property_locationt &loc,
  const std::string &note)
{
  if (verdict == property_verdictt::Failed)
    violation = true;

  std::scoped_lock lock(mutex);
  recorded_this_round.insert(property);
  auto [it, inserted] =
    results.emplace(property, property_resultt{verdict, note, loc});
  if (inserted)
    return;
  // An instance recorded off a cleared ASSERT carries no condition; keep the
  // one taken while the ASSERT was intact.
  expr2tc condition =
    is_nil_expr(loc.condition) ? it->second.loc.condition : loc.condition;
  if (it->second.unreached || verdict > it->second.verdict)
    it->second = property_resultt{verdict, note, loc};
  it->second.loc.condition = condition;
}

/// Takes back the proof \p result holds, if any.
static void withdraw(property_resultt &result)
{
  if (result.verdict != property_verdictt::Passed)
    return;
  result.verdict = property_verdictt::NotChecked;
  result.note.clear();
}

void property_verdict_tablet::record_undecided(
  const std::string &property,
  const property_locationt &loc)
{
  record(property, property_verdictt::NotChecked, loc);
  std::scoped_lock lock(mutex);
  withdraw(results.at(property));
}

void property_verdict_tablet::withdraw_passed()
{
  std::scoped_lock lock(mutex);
  for (auto &[property, result] : results)
    withdraw(result);
}

void property_verdict_tablet::record_unreached(
  const std::string &property,
  property_verdictt verdict,
  const property_locationt &loc,
  const std::string &note)
{
  std::scoped_lock lock(mutex);
  recorded_this_round.insert(property);
  results.emplace(property, property_resultt{verdict, note, loc, true});
}

void property_verdict_tablet::promote_unchecked_to_passed(bool whole_run)
{
  if (incomplete)
    return;

  std::scoped_lock lock(mutex);
  for (auto &[property, result] : results)
    if (
      result.verdict == property_verdictt::NotChecked &&
      (whole_run || recorded_this_round.contains(property)))
      result.verdict = property_verdictt::Passed;
}

void property_verdict_tablet::begin_round()
{
  std::scoped_lock lock(mutex);
  recorded_this_round.clear();
  incomplete = true;
}

void property_verdict_tablet::note_incomplete()
{
  incomplete = true;
}

std::string
reported_property_class(const optionst &options, const locationt &location)
{
  const auto reported = options.option_values.find("report-property-class");
  if (reported == options.option_values.end())
    return "";
  const std::string cls = id2string(location.get("property_class"));
  const std::vector<std::string> &classes = reported->second;
  return std::find(classes.begin(), classes.end(), cls) != classes.end() ? cls
                                                                         : "";
}

property_locationt classified_location(
  const optionst &options,
  const goto_programt::instructiont &pc,
  const std::string &description,
  const expr2tc &pointer)
{
  property_locationt loc = property_location(pc, description, pointer);
  loc.property_class = reported_property_class(options, pc.location);
  return loc;
}

property_verdict_tablet &verdict_table(const property_locationt &loc)
{
  return loc.property_class.empty() ? goto_functionst::property_verdicts
                                    : goto_functionst::reported_verdicts;
}

bool withholds_proofs(const optionst &options)
{
  return options.get_bool_option("k-step-property-table") &&
         (options.get_bool_option("base-case") ||
          goto_functionst::property_verdicts.is_incomplete());
}

bool withholds_symex_proofs(const optionst &options)
{
  return options.get_bool_option("k-step-property-table") &&
         (!options.get_bool_option("diagnose-unknown-properties") ||
          goto_functionst::property_verdicts.is_incomplete());
}

// True when a discharged claim is a candidate for vacuity probing. Vacuity
// asks whether a claim held only because its path was dead, which is a
// question about what the user meant to state -- so the probe is limited to
// claims the user wrote. An auto-generated safety check (overflow, array
// bounds, ...) discharged on an unreachable failure path is the intended
// result, not a warning, and every correct program with bounded arithmetic
// produces some (#5327). Naming the admitted claims rather than the rejected
// ones also keeps a newly added built-in check from poisoning verdicts.
// Excluded for a second reason: the loop-invariant pass's own synthetic
// assertions sit under an ASSUME(false) terminator, so any claim after the
// first loop's inductive step would always probe vacuous.
bool is_vacuity_probe_candidate(const std::string &claim_property)
{
  return claim_property == "assertion" ||
         claim_property == "contract ensures" ||
         claim_property == "assigns compliance";
}

bool property_verdict_tablet::all_passed() const
{
  std::scoped_lock lock(mutex);
  for (const auto &[property, result] : results)
    if (result.verdict != property_verdictt::Passed)
      return false;
  return true;
}

bool property_verdict_tablet::is_unproved(const std::string &property) const
{
  std::scoped_lock lock(mutex);
  const auto it = results.find(property);
  return it != results.end() && it->second.verdict > property_verdictt::Passed;
}

std::size_t property_verdict_tablet::unproved_count() const
{
  std::scoped_lock lock(mutex);
  return std::count_if(results.begin(), results.end(), [](const auto &entry) {
    return entry.second.verdict > property_verdictt::Passed;
  });
}

std::size_t property_verdict_tablet::size() const
{
  std::scoped_lock lock(mutex);
  return results.size();
}

std::map<std::string, property_resultt>
property_verdict_tablet::snapshot() const
{
  std::scoped_lock lock(mutex);
  return results;
}

/// Joins the result \p copy of another instance of an assertion to \p row.
static void join(property_resultt &row, const property_resultt &copy)
{
  // Whichever row comes first in the table, the joined one is ordered and
  // labelled alike.
  row.loc.instruction = std::min(row.loc.instruction, copy.loc.instruction);
  if (is_nil_expr(row.loc.condition))
    row.loc.condition = copy.loc.condition;

  const bool unchecked = row.verdict == property_verdictt::NotChecked ||
                         copy.verdict == property_verdictt::NotChecked;
  if (
    row.unreached != copy.unreached ? row.unreached
                                    : copy.verdict > row.verdict)
  {
    row.verdict = copy.verdict;
    row.note = copy.note;
    row.unreached = copy.unreached;
  }
  if (unchecked)
    withdraw(row);
}

std::map<std::string, property_resultt> property_verdict_tablet::report() const
{
  std::map<std::string, property_resultt> rows = snapshot();
  // The first row of each assertion that has copies, by its group and its key
  // without the instruction's address.
  std::map<std::pair<unsigned, std::string>, property_resultt *> joined;
  for (auto it = rows.begin(); it != rows.end();)
  {
    auto &[key, result] = *it;
    const unsigned group = result.loc.copy_group;
    if (group != 0)
    {
      const auto [first, inserted] = joined.try_emplace(
        std::pair(group, key.substr(0, key.rfind('\t'))), &result);
      if (!inserted)
      {
        join(*first->second, result);
        it = rows.erase(it);
        continue;
      }
    }
    ++it;
  }
  return rows;
}

void property_verdict_tablet::clear()
{
  std::scoped_lock lock(mutex);
  results.clear();
  recorded_this_round.clear();
  violation = false;
  incomplete = false;
}
