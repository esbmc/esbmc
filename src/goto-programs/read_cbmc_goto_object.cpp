#include <goto-programs/read_cbmc_goto_object.h>
#include <goto-programs/cbmc_adapter.h>
#include <goto-programs/goto_functions.h>
#include <goto-programs/goto_loop_invariant.h>
#include <goto-programs/goto_program_irep.h>
#include <irep2/irep2_utils.h>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <util/irep/migrate.h>
#include <util/message/message.h>
#include <util/irep/std_expr.h>
#include <util/symtab/symbol.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <utility>

bool is_cbmc_goto_magic(const unsigned char header[4])
{
  return header[0] == 0x7f && header[1] == 'G' && header[2] == 'B' &&
         header[3] == 'F';
}

unsigned cbmc_irep_readert::read_word()
{
  if (failed_)
    return 0;

  unsigned shift_distance = 0;
  // Accumulate in 64 bits so that bits shifted past bit 31 stay visible and an
  // over-wide varint is detectable rather than silently truncated.
  uint64_t res = 0;

  while (in.good())
  {
    if (shift_distance >= 64)
    {
      log_error("CBMC goto-binary: malformed varint (too many bytes)");
      failed_ = true;
      return 0;
    }

    unsigned byte = static_cast<unsigned char>(in.get());
    res |= static_cast<uint64_t>(byte & 0x7f) << shift_distance;
    shift_distance += 7;

    if (res > UINT32_MAX)
    {
      log_error("CBMC goto-binary: input number {} exceeds 32 bits", res);
      failed_ = true;
      return 0;
    }

    if ((byte & 0x80) == 0)
      return static_cast<unsigned>(res);
  }

  // Falling out of the loop means the stream ended mid-varint: `in.get()` past
  // EOF yields 0xff, whose continuation bit keeps the loop going until the
  // stream goes bad. Returning the partial value silently produced ireps with
  // no id, which migrate_expr then abort()ed on ("migrate expr failed") --
  // reachable from any truncated goto-binary.
  log_error("CBMC goto-binary: truncated varint (end of input)");
  failed_ = true;
  return 0;
}

std::string cbmc_irep_readert::read_string()
{
  if (failed_)
    return {};

  std::string result;

  while (in.good())
  {
    int c = in.get();
    if (c == 0 || c == EOF)
      break;
    if (c == '\\') // escaped char
    {
      int e = in.get();
      if (e == EOF)
        break;
      result.push_back(static_cast<char>(e));
    }
    else
      result.push_back(static_cast<char>(c));
  }

  return result;
}

irep_idt cbmc_irep_readert::read_string_ref()
{
  unsigned id = read_word();
  if (failed_)
    return irep_idt();

  auto it = string_cache.find(id);
  if (it != string_cache.end())
    return it->second;

  irep_idt s(read_string());
  string_cache.emplace(id, s);
  return s;
}

void cbmc_irep_readert::read_reference(irept &irep)
{
  unsigned id = read_word();
  if (failed_)
    return;

  auto it = irep_cache.find(id);
  if (it != irep_cache.end())
  {
    irep = it->second;
    return;
  }

  read_irep(irep);
  irep_cache.emplace(id, irep);
}

void cbmc_irep_readert::read_irep(irept &irep)
{
  irep.id(read_string_ref());

  // Guard each loop on failed_ so a malformed child (which sets the flag deep
  // in read_reference) stops the walk instead of spinning on garbage bytes.
  while (!failed_ && in.peek() == 'S')
  {
    in.get();
    irep.get_sub().emplace_back();
    read_reference(irep.get_sub().back());
  }

  while (!failed_ && in.peek() == 'N')
  {
    in.get();
    irep_idt name = read_string_ref();
    read_reference(irep.add(name));
  }

  while (!failed_ && in.peek() == 'C')
  {
    in.get();
    irep_idt name = read_string_ref();
    read_reference(irep.add(name));
  }

  if (failed_)
    return;

  if (in.get() != 0)
  {
    log_error("CBMC goto-binary: irep not terminated");
    failed_ = true;
  }
}

// A declared table count can never exceed the number of bytes left in the
// stream, since each element occupies at least one byte. A larger value is
// corrupt (or hostile) input: reject it before reserve()/the read loop so it
// cannot drive a multi-gigabyte allocation or a multi-billion-iteration spin
// (roadmap §4.7). A stream that cannot report its length (a non-seekable pipe)
// is left unchecked -- the reader's per-read EOF handling still bounds it, just
// less promptly.
static bool
implausible_count(std::istream &in, unsigned count, const char *what)
{
  const std::streampos pos = in.tellg();
  if (pos == std::streampos(-1))
    return false;

  in.seekg(0, std::ios::end);
  const std::streampos end = in.tellg();
  in.seekg(pos);
  if (in.tellg() != pos) // couldn't restore the read position; don't guess
    return false;

  if (static_cast<std::streamoff>(count) <= end - pos)
    return false;

  log_error("CBMC goto-binary: {} count {} exceeds input size", what, count);
  return true;
}

bool parse_cbmc_goto(
  std::istream &in,
  const std::string &filename,
  cbmc_parse_resultt &result)
{
  // Header: 0x7f 'G' 'B' 'F'
  unsigned char hdr[4];
  for (unsigned char &b : hdr)
    b = static_cast<unsigned char>(in.get());

  if (!is_cbmc_goto_magic(hdr))
  {
    log_error("`{}' is not a CBMC goto-binary", filename);
    return true;
  }

  cbmc_irep_readert reader(in);

  unsigned version = reader.read_word();
  if (version != 6)
  {
    log_error(
      "unsupported CBMC goto-binary version {} (only 6 is supported)", version);
    return true;
  }

  // Symbol table
  unsigned number_of_symbols = reader.read_word();
  if (reader.failed() || implausible_count(in, number_of_symbols, "symbol"))
    return true;
  result.symbols.reserve(number_of_symbols);
  for (unsigned i = 0; i < number_of_symbols; i++)
  {
    if (reader.failed())
      return true;

    cbmc_symbolt sym;
    reader.read_reference(sym.stype);
    reader.read_reference(sym.value);
    reader.read_reference(sym.location);
    sym.name = id2string(reader.read_string_ref());
    sym.module = id2string(reader.read_string_ref());
    sym.base_name = id2string(reader.read_string_ref());
    sym.mode = id2string(reader.read_string_ref());
    sym.pretty_name = id2string(reader.read_string_ref());

    // Ordering is kept for historical reasons and must be zero.
    unsigned ordering = reader.read_word();
    if (ordering != 0)
    {
      log_error("CBMC goto-binary: unexpected symbol ordering {}", ordering);
      return true;
    }

    sym.flags = reader.read_word();
    sym.is_type = (sym.flags & (1u << 15)) != 0;
    sym.is_weak = (sym.flags & (1u << 16)) != 0;
    sym.is_property = (sym.flags & (1u << 14)) != 0;
    sym.is_macro = (sym.flags & (1u << 13)) != 0;
    sym.is_exported = (sym.flags & (1u << 12)) != 0;
    sym.is_input = (sym.flags & (1u << 11)) != 0;
    sym.is_output = (sym.flags & (1u << 10)) != 0;
    sym.is_state_var = (sym.flags & (1u << 9)) != 0;
    sym.is_parameter = (sym.flags & (1u << 8)) != 0;
    sym.is_auxiliary = (sym.flags & (1u << 7)) != 0;
    sym.binding = (sym.flags & (1u << 6)) != 0;
    sym.is_lvalue = (sym.flags & (1u << 5)) != 0;
    sym.is_static_lifetime = (sym.flags & (1u << 4)) != 0;
    sym.is_thread_local = (sym.flags & (1u << 3)) != 0;
    sym.is_file_local = (sym.flags & (1u << 2)) != 0;
    sym.is_extern = (sym.flags & (1u << 1)) != 0;
    sym.is_volatile = (sym.flags & 1u) != 0;

    result.symbols.push_back(std::move(sym));
  }

  // Functions
  unsigned number_of_functions = reader.read_word();
  if (reader.failed() || implausible_count(in, number_of_functions, "function"))
    return true;
  result.functions.reserve(number_of_functions);
  for (unsigned i = 0; i < number_of_functions; i++)
  {
    if (reader.failed())
      return true;

    cbmc_functiont function;
    function.name = reader.read_string(); // raw string, not a string ref
    unsigned number_of_instructions = reader.read_word();
    if (
      reader.failed() ||
      implausible_count(in, number_of_instructions, "instruction"))
      return true;
    function.instructions.reserve(number_of_instructions);

    for (unsigned j = 0; j < number_of_instructions; j++)
    {
      if (reader.failed())
        return true;

      cbmc_instructiont instruction;
      reader.read_reference(instruction.code);
      reader.read_reference(instruction.source_location);
      instruction.instr_type = reader.read_word();
      reader.read_reference(instruction.guard);
      instruction.target_number = reader.read_word();

      unsigned target_count = reader.read_word();
      instruction.targets.reserve(target_count);
      for (unsigned t = 0; t < target_count; t++)
        instruction.targets.push_back(reader.read_word());

      unsigned label_count = reader.read_word();
      instruction.labels.reserve(label_count);
      for (unsigned l = 0; l < label_count; l++)
        instruction.labels.push_back(id2string(reader.read_string_ref()));

      function.instructions.push_back(std::move(instruction));
    }

    result.functions.push_back(std::move(function));
  }

  // A malformed encoding anywhere above leaves the reader in a failed state
  // with a partial parse; report it as a recoverable error, not a success.
  if (reader.failed())
    return true;

  return false;
}

// Constrain each object's base address to its ABI alignment. CBMC gives every
// object a highly-aligned base (empirically ≥ any scalar's natural alignment),
// but ESBMC only constrains objects whose type already carries an "alignment"
// attribute -- the frontend padding pass sets it on aggregates, but a plain
// `int x;` is left unconstrained. A cast such as `(uintptr_t)&x % 4 == 0` is
// then satisfiable-false and ESBMC reports a spurious misalignment (roadmap
// §4.3 / the corpus `NonNull::as_ref` mismatch). Setting the attribute the SMT
// layer already honours (smt_memspace.cpp asserts base % alignment == 0) closes
// that gap. max_alignment (the alignment of max_align_t) is >= the natural
// alignment of every scalar type, so it satisfies every real alignment check
// while matching CBMC's over-aligned bases; it is a power of two, so the base
// is trivially placeable (no UNSAT). Scoped to the CBMC --binary reader, so
// native frontends are unaffected. An existing (frontend/CBMC) alignment is
// kept as-is.
static void set_object_alignment(symbolt &symbol)
{
  if (symbol.is_type || symbol.get_type().is_code())
    return;
  typet type = symbol.get_type();
  if (type.id().empty() || type.id() == "empty")
    return;
  if (type.find("alignment").is_not_nil())
    return;
  const BigInt align(config.ansi_c.max_alignment());
  type.set("alignment", constant_exprt(align, size_type()));
  symbol.set_type(std::move(type));
}

// lift_call_expressions evaluates a call ahead of the LOOP_INVARIANT marker,
// which is faithful only where every evaluation of the invariant reaches it:
// not past the first operand of a short-circuit operator, nor under a binder.
// Kani lowers each loop invariant to such a call of a generated closure
// (#11051).
static bool
has_unliftable_side_effect(const expr2tc &expr, bool conditional = false)
{
  if (is_nil_expr(expr))
    return false;
  if (is_sideeffect2t(expr))
  {
    if (
      conditional ||
      to_sideeffect2t(expr).kind != sideeffect2t::allockind::function_call)
      return true;
  }
  else if (is_sideeffect_assign2t(expr))
    return true;

  if (is_forall2t(expr) || is_exists2t(expr))
    conditional = true;
  const bool short_circuit =
    is_and2t(expr) || is_or2t(expr) || is_implies2t(expr) || is_if2t(expr);
  bool found = false;
  unsigned idx = 0;
  expr->foreach_operand([&](const expr2tc &op) {
    found = found || has_unliftable_side_effect(
                       op, conditional || (short_circuit && idx > 0));
    ++idx;
  });
  return found;
}

// The adapter lifts a back edge's #spec_loop_invariant to "loop_invariant": a
// clause list from goto-cc, or one boolean expression. False when a clause
// cannot be expressed; dropping the invariant is then sound.
static bool build_invariant_marker(
  const irept &invariant,
  goto_programt::instructiont &marker)
{
  const bool is_clause_list = invariant.find("type").is_nil();
  for (const irept &clause :
       is_clause_list ? invariant.get_sub() : irept::subt{invariant})
  {
    expr2tc clause2;
    try
    {
      migrate_expr(static_cast<const exprt &>(clause), clause2);
    }
    catch (const std::string &e)
    {
      log_warning("CBMC goto-binary: ignoring a loop invariant: {}", e);
      return false;
    }
    if (has_unliftable_side_effect(clause2))
    {
      log_warning(
        "CBMC goto-binary: ignoring a loop invariant with a side effect");
      return false;
    }
    marker.add_loop_invariant(clause2);
  }
  return true;
}

// A target that cannot be migrated drops the clause, which only disables the
// frame rule.
static void
build_assigns_targets(const irept &assigns, goto_programt::instructiont &marker)
{
  std::list<expr2tc> targets;
  for (const irept &target : assigns.get_sub())
  {
    expr2tc target2;
    try
    {
      migrate_expr(static_cast<const exprt &>(target), target2);
    }
    catch (const std::string &e)
    {
      log_warning("CBMC goto-binary: ignoring a loop assigns clause: {}", e);
      return;
    }
    if (has_unliftable_side_effect(target2))
    {
      log_warning(
        "CBMC goto-binary: ignoring a loop assigns clause with a side effect");
      return;
    }
    targets.push_back(target2);
  }
  for (const expr2tc &target : targets)
    marker.add_loop_assigns_target(target);
}

// CBMC names loop N of function f `f.N`, counting every back edge of the
// binary, also one that no path reaches.
static void record_source_loops(const irep_idt &function, goto_programt &body)
{
  unsigned index = 0;
  for (auto &instruction : body.instructions)
    if (instruction.is_backwards_goto())
      instruction.source_loop.emplace(function, index++);
}

// Place each invariant as a LOOP_INVARIANT immediately before its loop head,
// where goto_loop_invariant looks for the marker __ESBMC_loop_invariant
// produces. Back edges keep targeting the head; a jump into the loop from
// before it is moved onto the marker, or it would skip the base case check.
static void add_loop_invariants(const irept &function_irep, goto_programt &body)
{
  auto ins = body.instructions.begin();
  for (const irept &ins_irep : function_irep.get_sub())
  {
    const irept &invariant = ins_irep.find("loop_invariant");
    goto_programt::instructiont marker(LOOP_INVARIANT);
    if (
      invariant.is_not_nil() && ins->is_backwards_goto() &&
      build_invariant_marker(invariant, marker))
    {
      build_assigns_targets(ins_irep.find("loop_assigns"), marker);
      const goto_programt::targett head = ins->targets.front();
      marker.location = head->location;
      marker.invariant_owner =
        goto_programt::instructiont::invariant_ownert::cbmc_contract;
      marker.function = head->function;
      const goto_programt::targett placed =
        body.instructions.insert(head, std::move(marker));
      for (auto &from : body.instructions)
        if (from.location_number < head->location_number)
          std::replace(from.targets.begin(), from.targets.end(), head, placed);
    }
    ++ins;
  }
  body.update();
}

bool read_cbmc_goto_object(
  std::istream &in,
  const std::string &filename,
  contextt &context,
  goto_functionst &goto_functions)
{
  cbmc_parse_resultt parsed;
  if (parse_cbmc_goto(in, filename, parsed))
    return true;

  cbmc_adapted_resultt adapted = adapt_cbmc_to_esbmc(std::move(parsed));

  // Symbol table — mirrors read_bin_goto_object's symbol loop.
  for (const irept &t : adapted.symbols)
  {
    symbolt symbol;
    symbol.from_irep(t);

    if (!symbol.is_type && symbol.get_type().is_code())
    {
      // Ensure an (empty) function exists for every function symbol and fix
      // up the function type.
      auto it = goto_functions.function_map.find(symbol.id);
      if (it == goto_functions.function_map.end())
        goto_functions.function_map.emplace(symbol.id, goto_functiont());
      goto_functions.function_map.at(symbol.id).type =
        migrate_symbol_type(symbol);
    }

    set_object_alignment(symbol);
    context.add(symbol);
  }

  // cbmc_adapter.cpp's fix_expression promotes CBMC's type-blind float
  // arithmetic to ieee_add/sub/mul/div, whose migrate_expr handlers
  // reference c:@__ESBMC_rounding_mode when no explicit rounding_mode
  // operand is present. That symbol isn't part of the CBMC binary itself;
  // normally esbmc_parseoptions.cpp's synthesize_cprover_additions defines
  // it via the C frontend before this function runs, but define it here too
  // so correctness doesn't depend on that unrelated driver step always
  // running first (mirrors ld_converter.cpp's identical fix for the LD
  // frontend).
  if (!context.find_symbol("c:@__ESBMC_rounding_mode"))
  {
    symbolt rounding_mode;
    rounding_mode.id = "c:@__ESBMC_rounding_mode";
    rounding_mode.name = "__ESBMC_rounding_mode";
    rounding_mode.module = "cbmc";
    rounding_mode.mode = "C";
    rounding_mode.lvalue = true;
    rounding_mode.static_lifetime = true;
    rounding_mode.file_local = false;
    rounding_mode.is_extern = false;
    rounding_mode.set_type(int_type2());
    rounding_mode.set_value(gen_zero(int_type2()));
    context.add(rounding_mode);
  }

  assert(migrate_namespace_lookup);

  // Function bodies — mirrors read_bin_goto_object's function loop.
  for (auto &named : adapted.functions)
  {
    const irep_idt fname = named.first;
    auto it = goto_functions.function_map.find(fname);
    if (it == goto_functions.function_map.end())
      goto_functions.function_map.emplace(fname, goto_functiont());
    goto_functiont &f = goto_functions.function_map.at(fname);
    convert(named.second, f.body);
    record_source_loops(fname, f.body);
    add_loop_invariants(named.second, f.body);
    f.body_available = !f.body.instructions.empty();
  }

  return false;
}
