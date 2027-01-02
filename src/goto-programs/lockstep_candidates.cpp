#include <goto-programs/lockstep_candidates.h>
#include <goto-programs/abstract-interpretation/interval_bound_checks.h>
#include <goto-programs/goto_loops.h>
#include <irep2/irep2_utils.h>
#include <langapi/language_util.h>
#include <util/arith/mp_arith.h>
#include <util/lang/c_types.h>
#include <util/message/message.h>
#include <util/symtab/symbol_generator.h>

#include <algorithm>
#include <map>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace
{
using instructiont = goto_programt::instructiont;
using targett = goto_programt::targett;
using const_targett = goto_programt::const_targett;

/// What a variable holds: what `first` held at the loop head, plus `second`.
/// Nothing when that is unknown.
using offsett = std::optional<std::pair<irep_idt, BigInt>>;

/// The variables an iteration has assigned so far.
using valuest = std::unordered_map<irep_idt, offsett, irep_id_hash>;

/// The analysis keeps one valuest for each instruction of a loop.
constexpr std::size_t max_loop_size = 1000;

struct stept
{
  expr2tc variable;
  BigInt by;
};

offsett value_of(const valuest &values, const irep_idt &name)
{
  const auto it = values.find(name);
  return it == values.end() ? offsett({name, 0}) : it->second;
}

offsett value_of(const valuest &values, expr2tc e)
{
  while (is_typecast2t(e) && is_bv_type(e))
    e = to_typecast2t(e).from;
  if (!is_bv_type(e))
    return {};
  if (is_symbol2t(e))
    return value_of(values, to_symbol2t(e).thename);
  if (!is_add2t(e) && !is_sub2t(e))
    return {};

  expr2tc base = *e->get_sub_expr(0);
  expr2tc addend = *e->get_sub_expr(1);
  simplify(base);
  simplify(addend);
  if (is_add2t(e) && is_constant_int2t(base))
    std::swap(base, addend);
  offsett value = value_of(values, base);
  if (!is_constant_int2t(addend))
    return {};
  const BigInt &by = to_constant_int2t(addend).value;
  if (value)
    value->second += is_add2t(e) ? by : -by;
  return value;
}

/// Makes unknown what \p into and \p from disagree on. Returns whether that
/// changed \p into.
bool join(valuest &into, const valuest &from)
{
  bool changed = false;
  const auto meet = [&](const irep_idt &name) {
    const offsett old = value_of(into, name);
    if (old && old != value_of(from, name))
    {
      into[name] = {};
      changed = true;
    }
  };
  for (const auto &entry : from)
    meet(entry.first);
  for (const auto &entry : valuest(into))
    meet(entry.first);
  return changed;
}

void execute(const instructiont &instruction, valuest &values)
{
  std::vector<irep_idt> reads;
  irep_idt assigned;
  reads_and_assigns(instruction, reads, assigned);
  if (assigned.empty())
    return;
  values[assigned] =
    instruction.is_assign()
      ? value_of(values, to_code_assign2t(instruction.code).source)
      : offsett();
}

/// \p value modulo 2^\p width, in the range of a signed or unsigned integer.
BigInt wrap(const BigInt &value, unsigned width, bool is_signed)
{
  return binary2integer(integer2binary(value, width), is_signed);
}

/// What one iteration of the loop from \p head leaves in the variables it
/// assigns, as far as all its paths agree.
valuest iteration_effect(
  const goto_programt &body,
  const_targett head,
  const std::unordered_set<const instructiont *> &members)
{
  // The values before each instruction, and under null those that reach the
  // head again.
  std::unordered_map<const instructiont *, valuest> before{{&*head, {}}};
  std::vector<const_targett> work{head};
  while (!work.empty())
  {
    const const_targett at = work.back();
    work.pop_back();
    valuest values = before.at(&*at);
    execute(*at, values);
    for (const const_targett &next : successors_of(body, at))
    {
      if (!members.contains(&*next))
        continue;
      const instructiont *key = next == head ? nullptr : &*next;
      const auto [it, first] = before.emplace(key, values);
      if ((first || join(it->second, values)) && key)
        work.push_back(next);
    }
  }
  return before[nullptr];
}

/// The integers that every iteration of the loop from \p head to \p back moves
/// by a constant other than 0, by width.
std::map<unsigned, std::vector<stept>> constant_steps(
  const goto_programt &body,
  const_targett head,
  const_targett back,
  const std::unordered_set<const instructiont *> &members)
{
  // By name, so that the candidates do not depend on the order of hashing.
  std::map<std::string, expr2tc> variables;
  for (const_targett it = head; it != back; ++it)
    if (it->is_assign())
    {
      const expr2tc &target = to_code_assign2t(it->code).target;
      if (is_bv_type(target) && check_var_name(target))
        variables.emplace(to_symbol2t(target).thename.as_string(), target);
    }

  const valuest effect = iteration_effect(body, head, members);
  std::map<unsigned, std::vector<stept>> steps;
  for (const auto &[name, variable] : variables)
  {
    const irep_idt &id = to_symbol2t(variable).thename;
    const offsett value = value_of(effect, id);
    if (!value || value->first != id)
      continue;
    const unsigned width = variable->type->get_width();
    const BigInt by = wrap(value->second, width, true);
    if (by != 0)
      steps[width].push_back({variable, by});
  }
  return steps;
}

BigInt magnitude(const BigInt &value)
{
  return value.is_negative() ? -value : value;
}

BigInt common_divisor(BigInt a, BigInt b)
{
  while (b != 0)
    a = std::exchange(b, a % b);
  return a;
}

class candidatest
{
public:
  explicit candidatest(contextt &context) : context(context)
  {
  }

  void add_to(goto_programt &body)
  {
    std::vector<targett> loops;
    Forall_goto_program_instructions (it, body)
      if (it->is_backwards_goto() && it->targets.size() == 1)
        loops.push_back(it);
    for (const targett &back : loops)
      add_to_loop(body, back);
  }

private:
  contextt &context;
  symbol_generator names{"c:@__ESBMC_lockstep$"};

  void add_to_loop(goto_programt &body, const targett &back)
  {
    const targett head = back->targets.front();
    const targett entry = before_havoc(body, head);
    const auto members = loop_members(body, head, back);
    if (
      entry == head || members.size() > max_loop_size ||
      entered_past_head(body, head, members))
      return;

    goto_programt saved;
    std::vector<expr2tc> equalities;
    for (auto &[width, steps] : constant_steps(body, head, back, members))
      relate(steps, saved, equalities);
    if (equalities.empty())
      return;

    for (instructiont &i : saved.instructions)
      mark(i, *head);
    for (const expr2tc &equality : equalities)
    {
      instructiont assume;
      assume.make_assumption(equality);
      mark(assume, *head);
      log_debug(
        "lockstep",
        "candidate {} at {}",
        from_expr(namespacet(context), "", equality),
        assume.location);
      body.insert_swap(head, assume);
    }
    body.insert_swap(entry, saved);
    body.update();
  }

  /// Relates the variable with the smallest step to each of the others.
  void relate(
    const std::vector<stept> &steps,
    goto_programt &saved,
    std::vector<expr2tc> &equalities)
  {
    if (steps.size() < 2)
      return;
    const stept &u = *std::min_element(
      steps.begin(), steps.end(), [](const stept &a, const stept &b) {
        return magnitude(a.by) < magnitude(b.by);
      });
    const expr2tc moved_u = distance(u.variable, saved);
    for (const stept &v : steps)
    {
      if (&v == &u)
        continue;
      const BigInt divisor = common_divisor(magnitude(u.by), magnitude(v.by));
      equalities.push_back(equality2tc(
        times(u.by / divisor, distance(v.variable, saved)),
        times(v.by / divisor, moved_u)));
    }
  }

  /// How far \p variable is from its value at the loop entry, which it saves.
  expr2tc distance(const expr2tc &variable, goto_programt &saved)
  {
    symbolt &symbol = names.new_symbol(context, variable->type);
    symbol.static_lifetime = true;
    const expr2tc initial = symbol2tc(variable->type, symbol.id);
    saved.add_instruction(ASSIGN)->code = code_assign2tc(initial, variable);
    const type2tc type = get_uint_type(variable->type->get_width());
    return sub2tc(
      type, typecast2tc(type, variable), typecast2tc(type, initial));
  }

  static expr2tc times(const BigInt &factor, const expr2tc &e)
  {
    if (factor == 1)
      return e;
    return mul2tc(
      e->type,
      constant_int2tc(e->type, wrap(factor, e->type->get_width(), false)),
      e);
  }

  static void mark(instructiont &i, const instructiont &at)
  {
    i.inductive_step_instruction = true;
    i.location = at.location;
    i.location.remove("property");
    i.location.comment(lockstep_comment);
    i.function = at.function;
  }

  /// The start of what goto_k_induction placed before \p head, where every
  /// jump to the loop from outside lands.
  static targett before_havoc(goto_programt &body, targett head)
  {
    std::unordered_set<const instructiont *> landings;
    for (const instructiont &i : body.instructions)
      if (i.is_goto() && !i.inductive_step_instruction)
        for (const targett &t : i.targets)
          landings.insert(&*t);
    targett entry = head;
    while (entry != body.instructions.begin() &&
           std::prev(entry)->inductive_step_instruction &&
           (entry == head || !landings.contains(&*entry)))
      --entry;
    return entry;
  }

  static bool entered_past_head(
    const goto_programt &body,
    const_targett head,
    const std::unordered_set<const instructiont *> &members)
  {
    forall_goto_program_instructions (it, body)
      if (!members.contains(&*it))
        for (const const_targett &next : successors_of(body, it))
          if (next != head && members.contains(&*next))
            return true;
    return false;
  }
};
} // namespace

void add_lockstep_candidates(goto_functionst &goto_functions, contextt &context)
{
  goto_functions.update();
  candidatest candidates(context);
  const auto reachable = reachable_functions(goto_functions);
  Forall_goto_functions (f_it, goto_functions)
    if (f_it->second.body_available && reachable.contains(f_it->first))
      candidates.add_to(f_it->second.body);
  goto_functions.update();
}
