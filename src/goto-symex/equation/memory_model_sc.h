#pragma once

#include <goto-symex/equation/ssa_step_algorithm.h>
#include <util/symtab/namespace.h>

#include <functional>
#include <map>
#include <set>
#include <vector>

/// The sequentially consistent memory model of --partial-order (#10990).
///
/// Gives every event a clock and prepends the constraints that make the
/// clocks an SC execution: program order within a thread, a total order on
/// the writes to each object, and for each read a choice of the write it
/// reads from, which must be the latest write to that object before the read.
/// An object that one thread alone accesses, apart from writes its spawner
/// makes before spawning it, needs no such choice: each read takes the latest
/// write program order puts before it.
/// A write that updates part of an object, such as an array element, also
/// reads the object, atomically with its write. A read of one element or
/// field chooses only among the writes that may touch it, and compares only
/// that part.
/// A spawned thread's events follow its spawn and precede every join on it,
/// and no other thread's event falls inside an atomic section. A join on a
/// symbolic thread id waits for the thread whose id it takes.
/// Without \p deadlocks, a thread that halts at an unwinding bound never
/// ends, and neither does a thread that joins it: neither that join nor any
/// later event happens. One that halts inside an atomic section keeps every
/// other event before it.
/// A lock is taken only if every earlier lock of its mutex was released
/// before it, and a trylock finds it busy only if a lock is held then; a
/// rwlock's read trylock, only if a write lock is held.
/// Two read locks of a rwlock need no release between them, and a rwlock
/// is released only by the thread that holds it.
/// An unlock that carries a symbol in its rhs, as one the operational model
/// of --lock-order-check checks does, defines it as whether its mutex is held.
/// Without \p deadlocks, an execution in which a thread waits forever for a
/// lock is not one of these, so its violations are not reported.
/// The constraints go first in the equation, so every claim depends on them.
/// Each event keeps its clock in its cond, for the trace to order steps by.
/// With \p races, a claim at the end of the equation for each pair of
/// conflicting events of different threads states that no execution places
/// them next to each other. Two events inside atomic sections never race,
/// and neither do accesses to an _Atomic object or field (C11 5.1.2.4p25),
/// which \p ns identifies, or to distinct elements or fields of an array or
/// struct, as each event's footprint (its original_lhs) names them. With \p
/// deadlocks, the events whose clock is below a free stop time form a prefix of
/// the execution, and only the locks in it need a release before them. A claim
/// states that no prefix leaves main, unless it called pthread_exit, and
/// every other thread that has events left, waiting on a held mutex or an
/// unfinished thread, with at least one thread waiting; a trylock never
/// waits. Every other claim is
/// checked on each prefix that reaches it, so a run in which some thread never
/// finishes still counts. A prefix that reaches a HALT, a bound cut or a failed
/// assumption, counts for no claim.
class memory_model_sct : public ssa_step_algorithm
{
public:
  explicit memory_model_sct(
    bool races = false,
    bool deadlocks = false,
    const namespacet *ns = nullptr)
    : ssa_step_algorithm(true), races(races), deadlocks(deadlocks), ns(ns)
  {
  }

  bool run(symex_target_equationt::SSA_stepst &steps) override;

  BigInt ignored() const override
  {
    return 0;
  }

  /// The data-race and deadlock claims the last run() appended.
  size_t claims_added() const override
  {
    return n_claims;
  }

protected:
  struct eventt
  {
    const symex_target_equationt::SSA_stept *step;
    expr2tc clock;
  };

  using joinedt = std::vector<std::pair<expr2tc, unsigned>>;

  std::vector<eventt> events;
  std::set<unsigned> threads;
  type2tc clock_type;
  std::map<unsigned, std::vector<size_t>> per_thread;
  std::map<irep_idt, std::vector<size_t>> reads, writes;
  std::vector<size_t> spawns, joins;
  std::map<irep_idt, std::vector<size_t>> locks, unlocks, busy;
  std::set<irep_idt> rwlocks;
  std::set<size_t> trylocks;
  std::set<size_t> in_atomic;
  symex_target_equationt::SSA_stepst constraints, claims;
  const bool races;
  const bool deadlocks;
  const namespacet *const ns;
  size_t n_claims = 0;
  expr2tc uncut = gen_true_expr();

  static irep_idt object_of(const symex_target_equationt::SSA_stept &step);
  /// The thread a SPAWN starts, or a JOIN with a constant id waits for.
  static unsigned thread_of(const symex_target_equationt::SSA_stept &step);
  /// The value a read, or an update of part of an object, observes.
  static const expr2tc &
  value_read(const symex_target_equationt::SSA_stept &step);
  /// \p a == \p b, element by element for an array of constant size and
  /// field by field for a struct: some solvers, Bitwuzla among them, do not
  /// decide an equality with a constant array that is not a top-level
  /// assertion.
  static expr2tc same_value(const expr2tc &a, const expr2tc &b);

  /// How many clock values the events need.
  virtual size_t clock_values(size_t n_events) const
  {
    return n_events;
  }
  virtual void isolate(size_t begin, size_t end);

  joinedt joined(const symex_target_equationt::SSA_stept &join) const;
  /// Clears the last run's state, numbers the events and gives each a clock.
  void start(symex_target_equationt::SSA_stepst &steps);
  void thread_order();
  void atomic_sections();
  void mutexes();
  void checked_unlocks();
  void constrain(const expr2tc &cond, const eventt &about);

private:
  void block_on_halted_joins(symex_target_equationt::SSA_stepst &steps) const;
  void collect(symex_target_equationt::SSA_stepst &steps);
  void program_order();
  void write_order();
  void read_from();
  void read_from(size_t r, const std::vector<size_t> &write_ids, bool by_part);
  expr2tc touches(size_t w, const expr2tc &part) const;
  expr2tc part_read(const symex_target_equationt::SSA_stept &step) const;
  bool written_whole_first(const std::vector<size_t> &write_ids) const;
  void private_read_from(
    const std::vector<size_t> &read_ids,
    const std::vector<size_t> &write_ids);
  void data_races();
  void claim_no_race(size_t a, size_t b);
  void claim_no_deadlock();
  void reached_claims_only(symex_target_equationt::SSA_stepst &steps) const;
  expr2tc cuts_not_reached() const;
  expr2tc finished(unsigned thread) const;
  expr2tc main_exited(const std::vector<size_t> &ids) const;
  expr2tc waits(size_t id) const;
  expr2tc held(
    const irep_idt &mutex,
    size_t query,
    const std::function<expr2tc(size_t)> &happened,
    bool write_locks_only = false) const;
  expr2tc on_same_mutex(size_t a, size_t b, std::vector<expr2tc> conds) const;
  expr2tc done(size_t id) const;
  void halt_inside(size_t begin, size_t halt);
  expr2tc before(size_t a, size_t b) const;
  bool is_atomic_bound(size_t id) const;
  bool is_atomic_object(const irep_idt &object) const;
  bool is_barrier_object(const irep_idt &object) const;
  bool is_atomic_access(
    const irep_idt &object,
    const symex_target_equationt::SSA_stept &step) const;
  bool is_private(
    const std::vector<size_t> &read_ids,
    const std::vector<size_t> &write_ids) const;
  bool same_thread(size_t a, size_t b) const;
};
