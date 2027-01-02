#ifndef CPROVER_GOTO_PROGRAMS_PROPERTY_VERDICT_H
#define CPROVER_GOTO_PROGRAMS_PROPERTY_VERDICT_H

#include <goto-programs/goto_program.h>
#include <util/irep/location.h>

#include <atomic>
#include <cstddef>
#include <map>
#include <mutex>
#include <set>
#include <string>

class optionst;

/// Outcome of checking one property. Ordered by dominance: when a property is
/// checked more than once in a run, the numerically greater verdict survives.
///
/// NotChecked is the weakest so that seeding the table with the program's whole
/// property set never masks a real verdict recorded later. It is not a failure
/// to report it: without --multi-property ESBMC solves one monolithic formula
/// and stops at the first violation, so the properties it never separated out
/// have genuinely not been decided, and saying so beats claiming they passed.
enum class property_verdictt
{
  NotChecked = 0,
  Passed = 1,
  Unknown = 2,
  Failed = 3
};

/// Where a property lives, kept apart from the table key so the report can sort
/// by source position and print a path once per file rather than once per line.
struct property_locationt
{
  std::string file;
  std::string function;
  std::string description;
  unsigned line = 0;
  unsigned column = 0;
  /// The asserting instruction's location_number and condition, when the
  /// property is that instruction's own assertion: they order and label rows
  /// of assertions that share a description and a position.
  unsigned instruction = 0;
  expr2tc condition;
  /// The source-level pointer a dereference check is about, else nil: it
  /// orders and labels the checks of several pointers at one position.
  expr2tc pointer;
  /// The asserting instruction's copy_group: the report lists an assertion and
  /// --loop-invariant's copies of it in one row.
  unsigned copy_group = 0;
  /// The class a CBMC goto-binary tagged the assertion with, when the report
  /// names the row after it rather than after the description.
  std::string property_class;
};

/// An assertion without a comment is described by this and its guard.
inline constexpr char uncommented_assertion_prefix[] = "assertion ";

/// Where the claim \p description raised at \p pc lives, with the assertion's
/// instruction and condition when the claim is \p pc's own assertion, or with
/// \p pointer when it checks a dereference of that pointer.
property_locationt property_location(
  const goto_programt::instructiont &pc,
  const std::string &description,
  const expr2tc &pointer = expr2tc());

/// The table key for the claim \p description raised at \p pc. Two assertions
/// can share a description and a source position -- `a[i] + a[j]` has two
/// array bound checks on one column -- so an assertion's key also names its
/// instruction; without it they share a row, and one's violation skips the
/// other. A dereference check symex raises there is told apart by \p pointer,
/// the source-level pointer it is about, so `*p + *q` has two NULL checks
/// (#13099). Any other claim keeps description and position only.
std::string property_key(
  const goto_programt::instructiont &pc,
  const std::string &description,
  const expr2tc &pointer = expr2tc());

/// A verdict together with where it applies and a note explaining how it was
/// reached -- that a discharge came from interval analysis rather than the
/// solver, or that it was vacuous. The note is empty when the verdict needs no
/// qualification.
struct property_resultt
{
  property_verdictt verdict;
  std::string note;
  property_locationt loc;
  /// Seeded by record_unreached(), and no record() has replaced it.
  bool unreached = false;
};

/// One verdict per property for a whole verification run.
///
/// `--multi-property` re-checks every property in every thread interleaving,
/// and a property can be discharged under one schedule while being violated
/// under another. Reporting each check as it happens then prints contradictory
/// verdicts for a single source assertion (esbmc/esbmc discussion #6391).
/// Recording verdicts here instead lets the run report each property once,
/// with the dominant verdict.
class property_verdict_tablet
{
public:
  /// Records \p verdict for \p property at \p loc, annotated with \p note.
  /// Keeps the dominant verdict when the property has already been checked.
  /// Safe to call from parallel solver threads.
  ///
  /// \p loc is required rather than defaulted: the report sorts and groups on
  /// it, so a caller that does not know where its property is would silently
  /// sort to the top of the table with no file or line.
  void record(
    const std::string &property,
    property_verdictt verdict,
    const property_locationt &loc,
    const std::string &note = "");

  /// Records that an instance of \p property is left for the solver. It takes
  /// back the Passed of an instance symex discharged, which says nothing of
  /// this one.
  void
  record_undecided(const std::string &property, const property_locationt &loc);

  /// Takes every Passed back: the run stopped where a later instance of a
  /// claim symex discharged was still out of reach.
  void withdraw_passed();

  /// Records \p verdict for a property no path has reached. It never displaces
  /// a row, and the first record() of the property replaces it whatever the
  /// verdicts, since that phase did reach it.
  void record_unreached(
    const std::string &property,
    property_verdictt verdict,
    const property_locationt &loc,
    const std::string &note);

  /// Raises every NotChecked entry recorded since the last begin_round() or
  /// clear() to Passed. Call only once the run has established that *all*
  /// properties hold -- a monolithic UNSAT refutes the disjunction of every
  /// claim violation, so each claim holds -- and never after a merely bounded
  /// round such as a k-induction base case. Does nothing while
  /// is_incomplete(). With \p whole_run it also raises the entries of earlier
  /// rounds, for a k-step strategy whose closing phase proved every k's claims
  /// at once and no longer raises some of them.
  void promote_unchecked_to_passed(bool whole_run = false);

  /// Records that a phase stopped before every property reached a verdict,
  /// disarming proofs until the next round completes.
  void note_incomplete();

  /// Starts the round of a k-step strategy's next base case or diagnostic
  /// pass, incomplete until complete_round(). A row this round never records is
  /// not promoted.
  void begin_round();

  /// Records that the round solved every claim it raised.
  void complete_round()
  {
    incomplete = false;
  }

  /// Whether a phase since the last clear() or complete_round() stopped short,
  /// or the round's base case has not completed.
  bool is_incomplete() const
  {
    return incomplete;
  }

  /// Whether every property in the table reached Passed. A k-step run's
  /// verdict follows its table, so a row it could not
  /// settle, or settled only vacuously, is not a proof of the program.
  bool all_passed() const;

  /// Whether \p property reached a verdict that rules out a proof of it.
  bool is_unproved(const std::string &property) const;

  /// How many properties is_unproved() holds for.
  std::size_t unproved_count() const;

  /// How many distinct properties have been checked.
  std::size_t size() const;

  /// Whether any property has been found violated. Lock-free, so it stays
  /// usable from the SIGALRM timeout handler, which must report an
  /// already-established violation before _exit() discards it.
  bool has_violation() const
  {
    return violation;
  }

  /// A copy of the results recorded so far, keyed by property.
  std::map<std::string, property_resultt> snapshot() const;

  /// snapshot() with one row for an assertion and its copies, which has their
  /// dominant verdict. An instance left unchecked takes back a Passed, since
  /// nothing proved that one.
  std::map<std::string, property_resultt> report() const;

  /// Discards all verdicts.
  void clear();

private:
  mutable std::mutex mutex;
  std::map<std::string, property_resultt> results;
  std::set<std::string> recorded_this_round;
  std::atomic<bool> violation{false};
  std::atomic<bool> incomplete{false};
};

/// The class --report-property-class reports the assertion at \p location
/// under, or empty when the assertion's verdict counts (#10875).
std::string
reported_property_class(const optionst &options, const locationt &location);

/// property_location(), with the class the claim is reported under, if any.
property_locationt classified_location(
  const optionst &options,
  const goto_programt::instructiont &pc,
  const std::string &description,
  const expr2tc &pointer = expr2tc());

/// The table a claim at \p loc belongs in: a reported check's answer is kept
/// apart from the run's verdicts.
property_verdict_tablet &verdict_table(const property_locationt &loc);

/// Whether a phase must leave a claim it discharges NotChecked rather than
/// Passed: under a k-step strategy, a base case always, and any other phase
/// while its round is incomplete.
bool withholds_proofs(const optionst &options);

/// withholds_proofs() for one instance of a claim that symex discharges. A k
/// step that fails to prove the program says nothing of the other instances, so
/// the claim is Passed only once a step closes and promotes it. The diagnostic
/// pass, which nothing follows, records its own.
bool withholds_symex_proofs(const optionst &options);

/// Whether --check-vacuity probes a claim of this property class.
bool is_vacuity_probe_candidate(const std::string &claim_property);

#endif
