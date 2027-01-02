#include "goto-programs/goto_binary_reader.h"
#include <util/base/stack_budget.h>
#include <util/base/threads.h>
#include "irep2/irep2_expr.h"
#include <util/lang/c_builtins.h>
#include <util/lang/c_sizeof.h>
#include <util/lang/c_typecast.h>
#include <util/lang/c_types.h>
#include <util/lang/exception_specification.h>
#include <util/lang/python_types.h>
#include <util/irep/std_code.h>
#include <util/config/config.h>
#include <irep2/irep2_utils.h>
#include <util/message/format.h>
#include <util/arith/arith_tools.h>
#include <util/irep/migrate.h>
#include <util/symtab/namespace.h>
#include <mutex>
#include <set>
#include <util/base/prefix.h>
#include <util/irep/pad_names.h>
#include <util/expr/string_constant.h>
#include <util/expr/type_byte_size.h>
#include <unordered_map>

/// An ESBMC intrinsic invoked from an *expression* position, as a
/// `sideeffect2t` of allockind::function_call carrying the call's result type.
///
/// It has to be an expression node, not a `code_function_call2t`: the latter is
/// void-typed, and an enclosing arithmetic constructor asserts on an operand
/// whose type is not its own -- CBMC serialises `object_size` under `+`, so the
/// abort landed while the binary was still being read, long before
/// lift_call_expressions() gets a chance to hoist the call out (#7410).
inline expr2tc invoke_intrinsic(
  const std::string &name,
  const typet &type,
  const std::vector<exprt> &args)
{
  assert(has_prefix(name, "c:@F@__ESBMC"));
  code_typet code_type;
  code_type.return_type() = type;
  code_type.type() = type;
  for (const exprt &arg : args)
    code_type.arguments().emplace_back(arg.type());

  exprt fn("symbol", code_type);
  fn.identifier(name);
  fn.name(name);

  expr2tc callee;
  migrate_expr(fn, callee);

  std::vector<expr2tc> arguments;
  arguments.reserve(args.size());
  for (const exprt &arg : args)
  {
    expr2tc migrated;
    migrate_expr(arg, migrated);
    arguments.push_back(migrated);
  }

  return side_effect_function_call2tc(migrate_type(type), callee, arguments);
}

// File for old irep -> new irep conversions.

// Due to the sins of the fathers, we need to have a namespace available during
// migration. There are now @ symbols embedded in variable names, so we can't
// detect the renaming level of a variable effectively. So, perform some hacks,
// by getting the top level parseoptions code to give us the global namespace,
// and use that to detect whether the symbol is renamed at all.
//
// Why is this a global? Because there are over three hundred call sites to
// migrate_expr, and it's a huge task to fix them all up to pass a namespace
// down.
thread_local const namespacet *migrate_namespace_lookup = nullptr;

/* struct_type2t/union_type2t have no per-member padding flag, so is_padding is
 * lost on the way back and a pad reads as a declared member. Re-derive it from
 * the name: every name add_padding reserves contains '#', which no C or C++
 * identifier may (pad_names.h). Partial by construction -- the #bitfield and
 * #extint type attributes are dropped with it and no name carries them, so a
 * round-tripped bit-field pad still reaches the wrong add_padding arm. */
static void restore_padding_flag(struct_union_typet::componentt &component)
{
  if (is_padding_name(component.get_name().as_string()))
    component.set_is_padding(true);
}

static struct_union_typet::componentst migrate_components_back(
  const std::vector<type2tc> &members,
  const std::vector<irep_idt> &names,
  const std::vector<irep_idt> &pretty_names,
  const std::vector<irep_idt> &base_names)
{
  struct_union_typet::componentst comps;
  for (std::size_t idx = 0; idx < members.size(); idx++)
  {
    struct_union_typet::componentt component;
    component.id("component");
    component.type() = migrate_type_back(members[idx]);
    component.set_name(names[idx]);
    component.pretty_name(pretty_names[idx]);
    // Only when there is one to restore. `base_name` is not a comment field, so
    // writing it empty inserts a named_sub key that irept::operator== compares,
    // making a round-tripped component unequal to the original (§46).
    if (idx < base_names.size() && !base_names[idx].empty())
      component.set_base_name(base_names[idx]);
    restore_padding_flag(component);
    comps.push_back(component);
  }
  return comps;
}

static code_typet::argumentst migrate_arguments_back(const code_type2t &ref2)
{
  code_typet::argumentst args;
  for (std::size_t i = 0; i < ref2.arguments.size(); i++)
  {
    args.emplace_back(migrate_type_back(ref2.arguments[i]));
    args.back().set_identifier(ref2.argument_names[i]);
    // Unreflected, so it may be absent on a type built by a frontend rather
    // than by migrate_type (§44).
    if (i < ref2.argument_base_names.size())
      args.back().cmt_base_name(ref2.argument_base_names[i]);
    if (i < ref2.argument_defaults.size() && ref2.argument_defaults[i])
      args.back().default_value() =
        migrate_expr_back(ref2.argument_defaults[i]);
  }
  return args;
}

static std::map<irep_idt, BigInt> bin2int_map_signed, bin2int_map_unsigned;
static threads_mutex<std::mutex> bin2int_map_signed_mutex,
  bin2int_map_unsigned_mutex;

const BigInt &binary2bigint(irep_idt binary, bool is_signed)
{
  std::map<irep_idt, BigInt> &ref =
    is_signed ? bin2int_map_signed : bin2int_map_unsigned;
  threads_mutex<std::mutex> &ref_mutex =
    is_signed ? bin2int_map_signed_mutex : bin2int_map_unsigned_mutex;

  std::scoped_lock lock(ref_mutex);

  std::map<irep_idt, BigInt>::iterator it = ref.find(binary);
  if (it != ref.end())
    return it->second;

  BigInt val = binary2integer(binary.as_string(), is_signed);

  std::pair<std::map<irep_idt, BigInt>::const_iterator, bool> res =
    ref.insert(std::pair<irep_idt, BigInt>(binary, val));
  return res.first->second;
}

static expr2tc fixup_containerof_in_sizeof(const expr2tc &_expr)
{
  if (is_nil_expr(_expr))
    return _expr;

  expr2tc expr = _expr;

  // Blast through all typecasts
  while (is_typecast2t(expr))
    expr = to_typecast2t(expr).from;

  // Base must be null; must start with an addressof.
  if (!is_address_of2t(expr))
    return _expr;

  const address_of2t &addrof = to_address_of2t(expr);
  return compute_pointer_offset(addrof.ptr_obj);
}

// Read the `#pragma unroll N` count off a loop codet. The clang C frontend
// stores it as a string irep attribute; goto_convert later turns it into the
// loop instruction's pragma_unroll_count. Migrating it onto the IREP2 loop
// kind lets the --irep2-bodies round-trip preserve the per-loop unwind bound
// (0 = no pragma).
static unsigned get_pragma_unroll(const exprt &expr)
{
  const irep_idt &p = expr.get("#pragma_unroll");
  return p.empty() ? 0 : std::stoul(p.as_string());
}

static pointer_ref_kindt pointer_ref_kind(const typet &type)
{
  if (type.get_bool("#rvalue_reference"))
    return pointer_ref_kindt::RVALUE;
  if (type.reference())
    return pointer_ref_kindt::LVALUE;
  return pointer_ref_kindt::NONE;
}

BigInt explicit_alignment(const typet &type)
{
  const irept &a = type.find("alignment");
  if (a.is_nil())
    return 0;

  BigInt v;
  if (to_integer(static_cast<const exprt &>(a), v))
    return 0;

  return v;
}

/// The n of a `#pragma pack(n)` in bytes, or zero when the record has none.
static unsigned int max_field_alignment(const typet &type)
{
  return atoi(type.get_string("max_field_alignment").c_str());
}

/// Type ids that carry no storage and so migrate to the empty type: an unset
/// or nil id; an ellipsis, which is not a type at all; clang's BoundMember,
/// the type of `obj.*pmf` before it is called, which is a placeholder rather
/// than storage -- clang_c_adjust::adjust_ptr_mem replaces the whole node with
/// the member function, and a ptr_mem2t typed empty is exactly that
/// placeholder, a pointer-to-*data*-member selection carrying the member's own
/// type (docs/roadmap/scope-clang-cpp-irep2.md §7.5); and the return types of a
/// destructor and of a constructor, which is a void method on an existing
/// object rather than something that returns a value.
static bool migrates_to_empty(const typet &type)
{
  return type.id().as_string().empty() || type.id() == "nil" ||
         type.id() == "ellipsis" || type.id() == typet::t_ptrmem ||
         type.id() == "destructor" || type.id() == "constructor";
}

static std::vector<irep_idt> struct_bases(const typet &type)
{
  std::vector<irep_idt> bases;
  for (const irept &b : type.find("bases").get_sub())
    bases.push_back(b.id());
  return bases;
}

static irep_idt ctor_dtor_marker(const typet &ret)
{
  return ret.id() == "constructor" || ret.id() == "destructor" ? ret.id()
                                                               : irep_idt();
}

// A dynamic specification is resolved by finalize_exception_specification;
// until then it lists its declared types under "exception_spec_decl".
static void migrate_exception_spec(
  const typet &type,
  irep_idt &kind,
  std::vector<irep_idt> &types,
  std::vector<type2tc> &decl)
{
  const irept &k = type.find(exception_specificationt::kind_attribute());
  if (k.is_nil())
    return;
  kind = k.id();
  for (const irept &t :
       type.find(exception_specificationt::types_attribute()).get_sub())
    types.push_back(t.id());
  for (const irept &t : type.find("exception_spec_decl").get_sub())
    decl.push_back(migrate_type(static_cast<const typet &>(t)));
}

static std::vector<expr2tc>
migrate_arg_defaults(const code_typet::argumentst &old_args)
{
  std::vector<expr2tc> defaults;
  for (std::size_t i = 0; i < old_args.size(); i++)
    if (old_args[i].has_default_value())
    {
      defaults.resize(old_args.size());
      migrate_expr(old_args[i].default_value(), defaults[i]);
    }
  return defaults;
}

static type2tc migrate_type0(const typet &type)
{
  if (type.id() == typet::t_bool)
  {
    if (type.get_bool("#bitfield"))
    {
      assert(!type.width().empty());
      return get_uint_type(strtol(type.width().c_str(), nullptr, 10));
    }
    return get_bool_type();
  }

  if (type.id() == typet::t_signedbv)
  {
    irep_idt width = type.width();
    unsigned int iwidth = strtol(width.as_string().c_str(), nullptr, 10);
    return signedbv_type2tc(iwidth, type.cmt_constant(), type.cpp_type());
  }

  if (type.id() == typet::t_unsignedbv)
  {
    irep_idt width = type.width();
    unsigned int iwidth = strtol(width.as_string().c_str(), nullptr, 10);
    return unsignedbv_type2tc(iwidth, type.cmt_constant(), type.cpp_type());
  }

  if (type.id() == "c_enum" || type.id() == "incomplete_c_enum")
  {
    // 6.7.2.2.3 of C99 says enumeration values shall have "int" types.
    return signedbv_type2tc(config.ansi_c.int_width);
  }

  if (type.id() == typet::t_intcap)
    return signedbv_type2tc(config.ansi_c.capability_width());

  if (type.id() == typet::t_uintcap)
    return unsignedbv_type2tc(config.ansi_c.capability_width());

  if (type.id() == typet::t_array)
  {
    type2tc subtype = migrate_type(type.subtype());

    expr2tc size;
    bool is_infinite = false;

    if (type.find(typet::a_size).id() == "infinity")
    {
      is_infinite = true;
    }
    else
    {
      exprt sz = static_cast<const exprt &>(type.find(typet::a_size));
      migrate_expr(sz, size);
      simplify(size);
      size = fixup_containerof_in_sizeof(size);
    }

    return array_type2tc(subtype, size, is_infinite);
  }
  else if (type.id() == typet::t_vector)
  {
    type2tc subtype = migrate_type(type.subtype());
    expr2tc size;

    assert(
      (type.find(typet::a_size).id() != "infinity") &&
      "Vector type has a constant size\n"
      "Please, refer to: "
      "https://clang.llvm.org/docs/"
      "LanguageExtensions.html#vectors-and-extended-vectors");
    exprt sz = static_cast<const exprt &>(type.find(typet::a_size));
    migrate_expr(sz, size);
    simplify(size);
    size = fixup_containerof_in_sizeof(size);
    return vector_type2tc(subtype, size);
  }

  if (type.id() == typet::t_pointer)
  {
    // Don't recursively look up anything through pointers.
    type2tc subtype = migrate_type(type.subtype());

    return pointer_type2tc(
      subtype, type.can_carry_provenance(), pointer_ref_kind(type));
  }

  if (type.id() == typet::t_empty)
    return get_empty_type();

  if (type.id() == typet::t_symbol)
    return symbol_type2tc(type.identifier());

  if (type.id() == typet::t_struct)
  {
    std::vector<type2tc> members;
    std::vector<irep_idt> names;
    std::vector<irep_idt> pretty_names;
    std::vector<irep_idt> base_names;
    const struct_typet &strct = to_struct_type(type);
    const struct_union_typet::componentst &comps = strct.components();

    for (const auto &comp : comps)
    {
      type2tc ref = migrate_type(comp.type());

      members.push_back(ref);
      names.push_back(comp.get(typet::a_name));
      pretty_names.push_back(comp.get(typet::a_pretty_name));
      base_names.push_back(comp.get_base_name());
    }

    irep_idt name = type.get("tag");
    if (name.as_string().empty())
      name = type.get("name"); // C++

    bool packed = type.get_bool("packed");

    return struct_type2tc(
      members,
      names,
      pretty_names,
      name,
      packed,
      base_names,
      explicit_alignment(type),
      python_aggregate_kind(type),
      type.find("bases").is_not_nil(),
      struct_bases(type),
      max_field_alignment(type));
  }

  if (type.id() == typet::t_union)
  {
    std::vector<type2tc> members;
    std::vector<irep_idt> names;
    std::vector<irep_idt> pretty_names;
    const struct_union_typet &strct = to_union_type(type);
    const struct_union_typet::componentst &comps = strct.components();

    for (const auto &comp : comps)
    {
      type2tc ref = migrate_type(comp.type());

      members.push_back(ref);
      names.push_back(comp.get(typet::a_name));
      pretty_names.push_back(comp.get(typet::a_pretty_name));
    }

    irep_idt name = type.get("tag");
    if (name.as_string().empty())
      name = type.get("name"); // CBMC serializes the aggregate tag under "name"
    return union_type2tc(
      members,
      names,
      pretty_names,
      name,
      type.get_bool("packed"),
      explicit_alignment(type),
      max_field_alignment(type));
  }

  if (type.id() == typet::t_fixedbv)
  {
    unsigned int width_bits = to_fixedbv_type(type).get_width();
    unsigned int int_bits = to_fixedbv_type(type).get_integer_bits();

    return fixedbv_type2tc(width_bits, int_bits);
  }

  if (type.id() == typet::t_floatbv)
  {
    unsigned int frac_bits = to_floatbv_type(type).get_f();
    unsigned int expo_bits = to_floatbv_type(type).get_e();

    return floatbv_type2tc(frac_bits, expo_bits, type.cpp_type());
  }

  if (type.id() == typet::t_complex)
  {
    // C `_Complex T` lowers to a 2-component struct (real, imag) in the
    // legacy irept; the irep2 representation is just the element type.
    return complex_type2tc(migrate_type(to_complex_type(type).base_type()));
  }

  if (type.id() == typet::t_code)
  {
    const code_typet &ref = static_cast<const code_typet &>(type);

    std::vector<type2tc> args;
    std::vector<irep_idt> arg_names;
    bool ellipsis = false;

    if (ref.has_ellipsis())
      ellipsis = true;

    std::vector<irep_idt> arg_base_names;
    const code_typet::argumentst &old_args = ref.arguments();
    for (const auto &old_arg : old_args)
    {
      type2tc tmp = migrate_type(old_arg.type());
      args.push_back(tmp);
      arg_names.push_back(old_arg.get_identifier());
      arg_base_names.push_back(old_arg.cmt_base_name());
    }

    // Don't migrate return type if it's a symbol. There are a variety of C++
    // things where a method returns itself, or similar.
    type2tc ret_type;
    if (type.return_type().id() == typet::t_symbol)
    {
      ret_type = symbol_type2tc(type.return_type().identifier());
    }
    else
    {
      ret_type = migrate_type(static_cast<const typet &>(type.return_type()));
    }

    irep_idt exc_kind;
    std::vector<irep_idt> exc_types;
    std::vector<type2tc> exc_decl;
    migrate_exception_spec(type, exc_kind, exc_types, exc_decl);

    const typet &ret = ref.return_type();
    return code_type2tc(
      args,
      ret_type,
      arg_names,
      ellipsis,
      arg_base_names,
      migrate_arg_defaults(old_args),
      exc_kind,
      exc_types,
      ctor_dtor_marker(ret),
      ret.get_bool("#implicit_union_copy_move_constructor"),
      exc_decl,
      type.get_bool("#prototyped"));
  }

  if (type.id() == "cpp-name")
  {
    // No type,
    std::vector<type2tc> template_args;
    const exprt &cpy = (const exprt &)type;
    assert(cpy.get_sub()[0].id() == "name");
    irep_idt name = cpy.get_sub()[0].identifier();

    // Fetch possibly nonexistant template arguments.
    if (cpy.operands().size() == 2)
    {
      assert(cpy.get_sub()[0].id() == "template_args");
      forall_irep (it, cpy.get_sub())
      {
        assert((*it).id() == "type");
        type2tc tmptype = migrate_type((*it).type());
        template_args.push_back(tmptype);
      }
    }

    return cpp_name_type2tc(name, template_args);
  }

  if (migrates_to_empty(type))
    return get_empty_type();

  if (type.id() == "incomplete_array")
  {
    // Hurrr. Mark as being infinite in size.
    // XXX find a way of ensuring that only extern-qualified arrays are handled
    // here, and nothing else can get here?
    expr2tc size;

    type2tc subtype = migrate_type(type.subtype());

    return array_type2tc(subtype, size, true);
  }

  if (type.id() == "incomplete_struct" || type.id() == "incomplete_union")
  {
    // Only time that this occurs and the type checking code doesn't complain,
    // is when we take the /address/ of an incomplete struct. That's fine,
    // because we still can't access it as an incomplete struct. So just return
    // an infinitely sized array of characters, the most permissive approach to
    // something that shouldn't happen.
    return array_type2tc(get_uint8_type(), expr2tc(), true);
  }

  // Logged as well as thrown: migrate_* is reachable from paths with no
  // enclosing handler (unit tests, c2goto), where an escaping std::string
  // reaches std::terminate without its content ever being printed. The log
  // carries the full recursive dump because a bare id is not enough to
  // identify struct_tag/c_bit_field, whose identity lives in namedSub.
  log_error("Unexpected type: {}", type);
  throw std::string("Unexpected type: ") + id2string(type.id());
}

type2tc migrate_type(const typet &type)
{
  if (type.can_carry_provenance())
    assert(
      type.id() == typet::t_pointer || type.id() == "c_enum" ||
      type.id() == typet::t_intcap || type.id() == typet::t_uintcap);
  type2tc ty2 = migrate_type0(type);
  return ty2;
}

type2tc migrate_symbol_type(const symbolt &sym)
{
  // The IREP2 form is the source of truth on `symbolt`; get_type2() returns
  // the stored field directly (lazily populated if a legacy-side setter
  // wrote last). Kept as a named chokepoint so the round-trip cross-check
  // below runs on every real symbol type the pipeline reads.
  const type2tc &result = sym.get_type2();
#ifndef NDEBUG
  // Round-trip cross-check: the stored IREP2 form must be stable under a
  // legacy back-and-forth migration. Unit/util/migrate.test.cpp proves this
  // for synthetic types; asserting it here exercises it on every real symbol
  // the pipeline reads. Skip nil sources -- migrate_type_back null-derefs on
  // them, and a nil source has no legacy form to compare against anyway.
  assert(
    (is_nil_type(result) ||
     migrate_type(migrate_type_back(result)) == result) &&
    "symbol type not stable under IREP2<->irept round-trip");
#endif
  return result;
}

void migrate_symbol_value(const symbolt &sym, expr2tc &dest)
{
  // The IREP2 form is the source of truth on `symbolt`; get_value2() returns
  // it directly (lazily populated if a legacy-side setter wrote last). Note
  // this is NOT the chokepoint its type counterpart is: it has one caller
  // (contracts.cpp), against 34 for migrate_symbol_type, because symbol values
  // are read through get_value()/get_value2() directly. The cross-check below
  // therefore covers one C contract path, not the pipeline at large.
  dest = sym.get_value2();
#ifndef NDEBUG
  // Cross-check: assert the IREP2 value form is stable under the
  // migration round-trip migrate_expr(migrate_expr_back(e)) == e.
  // migrate_expr_back covers every expr2t kind a symbol value may hold,
  // but we still skip function bodies (no caller goes through this path on
  // them today, and the assertion would force a potentially-large body
  // round-trip for no signal) and nil values (vacuous).
  if (!sym.get_type().is_code() && !sym.get_value().is_nil())
  {
    expr2tc roundtrip;
    migrate_expr(migrate_expr_back(dest), roundtrip);
    assert(
      roundtrip == dest &&
      "symbol value not stable under IREP2<->irept round-trip");
  }
#endif
}

void set_symbol_type(symbolt &sym, const type2tc &t)
{
  // Route through the IREP2-side setter on symbolt. The setter stores `t`
  // as the source of truth; the legacy `typet` is derived lazily on the
  // next get_type() call via migrate_type_back.
  sym.set_type(t);
}

expr2tc symbol_expr2tc(const symbolt &sym)
{
  // IREP2 form of symbol_expr(sym): a level-0 symbol2t carrying the symbol's
  // IREP2 type (B2 source of truth) and identifier. The legacy display name is
  // not represented in IREP2 (and migrate_expr drops it on the same path).
  return symbol2tc(migrate_symbol_type(sym), sym.id);
}

expr2tc side_effect_function_call2tc(
  const type2tc &return_type,
  const expr2tc &function,
  const std::vector<expr2tc> &arguments)
{
  // Mirrors migrate_expr's lowering of side_effect_expr_function_callt:
  // operand = callee, arguments = args, nil size, and an *empty* (not nil)
  // alloctype -- the legacy node carries no #type, and migrate_type of the
  // resulting empty typet is the empty type, so the empty type is the canonical
  // round-trip-stable form here (a nil alloctype would canonicalise to empty).
  return sideeffect2tc(
    return_type,
    function,
    expr2tc(),
    arguments,
    get_empty_type(),
    sideeffect2t::allockind::function_call);
}

static const typet &decide_on_expr_type(const exprt &side1, const exprt &side2)
{
  // For some arithmetic expr, decide on the result of operating on them.

  // First, if either are pointers, use that.
  if (side1.type().id() == typet::t_pointer)
    return side1.type();
  if (side2.type().id() == typet::t_pointer)
    return side2.type();

  // Then, fixedbv's/floatbv's take precedence.
  if (
    (side1.type().id() == typet::t_fixedbv) ||
    side1.type().id() == typet::t_floatbv)
    return side1.type();
  if (
    (side2.type().id() == typet::t_fixedbv) ||
    side2.type().id() == typet::t_floatbv)
    return side2.type();

  // If one operand is bool, return the other, as that's either bool or will
  // have a higher rank.
  if (side1.type().id() == typet::t_bool)
    return side2.type();
  if (side2.type().id() == typet::t_bool)
    return side1.type();

  assert(
    side1.type().id() == typet::t_unsignedbv ||
    side1.type().id() == typet::t_signedbv);
  assert(
    side2.type().id() == typet::t_unsignedbv ||
    side2.type().id() == typet::t_signedbv);

  unsigned int side1_width = atoi(side1.type().width().as_string().c_str());
  unsigned int side2_width = atoi(side2.type().width().as_string().c_str());

  if (side1.type().id() == side2.type().id())
  {
    if (side1_width > side2_width)
      return side1.type();

    return side2.type();
  }

  // Differing between signed/unsigned bv type. Take unsigned if greatest.
  if (side1.type().id() == typet::t_unsignedbv && side1_width >= side2_width)
    return side1.type();

  if (side2.type().id() == typet::t_unsignedbv && side2_width >= side1_width)
    return side2.type();

  // Otherwise return the signed one;
  if (side1.type().id() == typet::t_signedbv)
    return side1.type();

  return side2.type();
}

// Called when we have an expression (such as 'add') with more than two
// operands. irep2 only allows for binary expressions, so these have to be
// decomposed into a chain of add expressions, or similar.
static exprt splice_expr(const exprt &expr)
{
  // Duplicate
  exprt expr_recurse = expr;

  // Have we reached the bottom?
  if (expr.operands().size() == 2)
  {
    // Finish; optionally deduce type.
    if (expr.type().id() == "nil")
    {
      const typet &subexpr_type = decide_on_expr_type(expr.op0(), expr.op1());
      expr_recurse.type() = subexpr_type;
    }
    return expr_recurse;
  }

  // Remove back operand from recursive expr.
  exprt popped = expr_recurse.operands()[expr_recurse.operands().size() - 1];
  expr_recurse.operands().pop_back();

  // Set type to nil, so that subsequent calls to slice_expr deduce the
  // type themselves.
  expr_recurse.type().id("nil");
  exprt base = splice_expr(expr_recurse);

  // We now have an expr covering the rest of the expr, and an additional
  // operand; combine them into a new binary operation.
  exprt expr_twopart(expr.id());
  expr_twopart.copy_to_operands(base, popped);

  // Pick a type; if the incoming expr has no type, deduce it; if it does have
  // a type, use that one.
  if (expr.type().id() == "nil")
  {
    const typet &subexpr_type = decide_on_expr_type(base, popped);
    expr_twopart.type() = subexpr_type;
  }
  else
  {
    expr_twopart.type() = expr.type();
  }

  assert(expr_twopart.type().id() != "nil");
  return expr_twopart;
}

static void splice_expr(const exprt &expr, expr2tc &new_expr_ref)
{
  exprt newexpr = splice_expr(expr);
  migrate_expr(newexpr, new_expr_ref);
}

/// Clang does not cast a binary operator's real operand to complex -- it hands
/// over `double + _Complex double` and leaves the promotion to the consumer, so
/// clang_c_adjust's complex lowering pairs the real with a zero imaginary part
/// before anything migrates. Under --clang-c-irep2-adjust-only that pass does
/// not run and the mixed node reaches the arith constructors, whose width
/// assertion fires before clang_c_adjust_irep2 can lower it. The promotion is a
/// pure function of the node's type and the operand, so migration may do it
/// (§80).
static void promote_complex_operand(const type2tc &t, expr2tc &op)
{
  if (is_complex_type(op->type))
    return;

  const type2tc &et = to_complex_type(t).subtype;
  op = constant_struct2tc(t, std::vector<expr2tc>{op, gen_zero(et)});
}

/// C11 6.3.2.1p3. clang_c_convert drops CK_ArrayToPointerDecay and leaves
/// clang_c_adjust to insert the `&a[0]`, so an expression migrated before that
/// pass -- which --clang-c-irep2-adjust-only does -- still carries the array,
/// and add2t/sub2t assert on it (esbmc/esbmc#4715).
static void decay_array_operand(expr2tc &op)
{
  if (is_nil_expr(op) || !is_array_type(op->type))
    return;

  const type2tc &elem = to_array_type(op->type).subtype;
  op = address_of2tc(
    elem, index2tc(elem, op, gen_zero(migrate_type(index_type()))));
}

/// Whether \p id is a binary operator that promotes a real operand to complex.
/// An index or a comma of complex type does not.
static bool promotes_to_complex(const irep_idt &id)
{
  return id == "+" || id == "-" || id == "*" || id == "/" || id == "ieee_add" ||
         id == "ieee_sub" || id == "ieee_mul" || id == "ieee_div";
}

static void
convert_operand_pair(const exprt &expr, expr2tc &arg1, expr2tc &arg2)
{
  migrate_expr(expr.op0(), arg1);
  migrate_expr(expr.op1(), arg2);

  if (expr.type().id() == "complex" && promotes_to_complex(expr.id()))
  {
    const type2tc t = migrate_type(expr.type());
    promote_complex_operand(t, arg1);
    promote_complex_operand(t, arg2);
  }
}

static bool handle_introspection_expr(const exprt &expr, expr2tc &new_expr_ref)
{
  if (expr.id() == "isinstance" || expr.id() == "hasattr")
  {
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    new_expr_ref = expr.id() == "isinstance" ? isinstance2tc(op0, op1)
                                             : hasattr2tc(op0, op1);
    return true;
  }
  return false;
}

expr2tc sym_name_to_symbol(const irep_idt &init, const type2tc &type)
{
  const symbolt *sym = migrate_namespace_lookup->lookup(init);
  symbol2t::renaming_level target_level;
  unsigned int level1_num = 0;
  unsigned int thread_num = 0;
  unsigned int node_num = 0;
  unsigned int level2_num = 0;

  const std::string &thestr = init.as_string();
  // If this is an existing symbol name, then we're not renamed at all. Can't
  // rely on @ and ! symbols in the string "sadly".
  if (sym)
  {
    // This is a level0 name.

    // Funkyness: use the global symbol table type. Why? Because various things
    // out there get parsed in with a partial type, i.e. something where a
    // function prototype is declared, or perhaps a pointer to an incomplete
    // type (but that's less of an issue). This then screws up future hash
    // tables, where symbols can have different types, and thus have different
    // hashes.
    // Fix this by ensuring that /all/ symbols with the same name use the type
    // from the global symbol table.
    return symbol2tc(
      migrate_symbol_type(*sym),
      init,
      symbol_renaming_level::level0,
      0,
      0,
      0,
      0);
  }
  if (
    init.as_string().starts_with("cs$") ||
    init.as_string().starts_with("kindice$") ||
    init.as_string().starts_with("s$") ||
    init.as_string().compare(0, 5, "i$") == 0)
  {
    // This is part of k-induction, where the type is slowly accumulated over
    // time, and the symbol never makes its way into the symbol table :|
    return symbol2tc(type, init, symbol_renaming_level::level0, 0, 0, 0, 0);
  }

  // Renamed to at least level 1,
  size_t at_pos = thestr.rfind('?');
  size_t exm_pos = thestr.rfind('!');
  size_t end_of_name_pos = at_pos;

  // A renaming suffix follows the base name, which for a C++ symbol (a clang
  // USR) can itself contain '#' and '&', so search for its marks after the '?'.
  const size_t suffix_pos = at_pos == std::string::npos ? 0 : at_pos;
  size_t and_pos;
  size_t hash_pos;
  if (thestr.find('#', suffix_pos) == std::string::npos)
  {
    // We're level 1.
    target_level = symbol_renaming_level::level1;
    and_pos = thestr.size();
    hash_pos = thestr.size();
  }
  else
  {
    // Level 2
    target_level = symbol_renaming_level::level2;
    and_pos = thestr.find('&', suffix_pos);
    hash_pos = thestr.find('#', suffix_pos);

    if (at_pos == std::string::npos)
    {
      // A renamed name spells the node counter between '&' and '#', so '&'
      // comes first. A C++ symbol id has them the other way round or not at
      // all: a clang USR is full of '#', and a reference parameter's mangling
      // contains '&'. Claiming one as renamed either truncates it at the '&' --
      // collapsing two ids that share a prefix onto one symbol -- or appends
      // `&0#0` to it on the way back (frontends-to-irep2.md §55). It is not
      // renamed; it is a name this namespace has not been shown.
      if (and_pos == std::string::npos || hash_pos < and_pos)
        return symbol2tc(type, init, symbol_renaming_level::level0, 0, 0, 0, 0);

      // However, it's L2 global.
      target_level = symbol_renaming_level::level2_global;
      end_of_name_pos = and_pos;
    }
  }

  // Whatever level we're at, set the base name to be nonrenamed.
  irep_idt thename = irep_idt(thestr.substr(0, end_of_name_pos));

  if (target_level != symbol_renaming_level::level2_global)
  {
    // Check that at_pos and exm_pos are valid before using them
    if (at_pos == std::string::npos || exm_pos == std::string::npos)
    {
      /* A level0 symbol carries no renaming delimiters by definition, so their
       * absence is not an anomaly: all this has established is that the symbol
       * was not in the namespace, which is ordinary while a context is still
       * being built -- an implicitly-declared callee, or a local reached before
       * it is added. There is nothing for a reader to act on, and it fired once
       * per occurrence. */
      log_debug(
        "migrate",
        "migrate_expr: symbol '{}' is not in the namespace; treating as "
        "level0 with base name '{}'",
        init,
        thename);
      return symbol2tc(
        type, thename, symbol_renaming_level::level0, 0, 0, 0, 0);
    }

    std::string atstr = thestr.substr(at_pos + 1, exm_pos - at_pos - 1);
    std::string exmstr = thestr.substr(exm_pos + 1, and_pos - exm_pos - 1);

    char *endatptr;
    char *endexmptr;
    level1_num = strtol(atstr.c_str(), &endatptr, 10);
    // assertion could fail due to invalid symbol identifier.
    assert(endatptr != atstr.c_str());
    thread_num = strtol(exmstr.c_str(), &endexmptr, 10);
    assert(endexmptr != exmstr.c_str());
  }

  if (target_level == symbol_renaming_level::level1)
  {
    return symbol2tc(type, thename, target_level, level1_num, 0, thread_num, 0);
  }

  std::string andstr = thestr.substr(and_pos + 1, hash_pos - and_pos - 1);
  std::string hashstr =
    thestr.substr(hash_pos + 1, thestr.size() - hash_pos - 1);

  node_num = atoi(andstr.c_str());
  level2_num = atoi(hashstr.c_str());
  return symbol2tc(
    type, thename, target_level, level1_num, level2_num, thread_num, node_num);
}

namespace
{
/* migrate_expr recurses once per level of expression nesting, and its frame is
 * large: ~150 branches whose locals clang does not coalesce, measured at ~16KB
 * a level. A deeply nested expression therefore exhausts even the 512MB stack
 * main() hands us and dies with SIGSEGV instead of a diagnostic (#5048). */
using migrate_stack_guardt = stack_budget_guardt<struct migrate_tagt>;

/* Called rather than inlined into migrate_expr: that function is already far
 * past the complexity gate, so a bare `if` there fails the build. */
void enforce_migrate_stack_budget(const migrate_stack_guardt &stack_guard)
{
  if (stack_guard.exceeded(default_stack_budget))
  {
    log_error(
      "expression nesting is too deep to migrate: {} MiB of stack used. "
      "Simplify or split the input expression.",
      stack_guard.bytes_used() / (1024 * 1024));
    abort();
  }
}
} // namespace

/// sizeof(T): op0 (a type_exprt) carries the measured type T, op1 the
/// eagerly-computed byte-size value. Both become reflected sizeof2t fields,
/// replacing the legacy sizeof-type side channel (esbmc/esbmc#5337).
static expr2tc migrate_sizeof(const exprt &expr)
{
  // The frontends always produce the type operand; fail closed rather than
  // over-read it in a release build.
  if (expr.operands().empty())
  {
    log_error("sizeof node must carry a type operand and a value operand");
    abort();
  }

  const type2tc type = migrate_type(expr.type());
  const type2tc measured = migrate_type(expr.op0().type());
  expr2tc value;

  if (expr.operands().size() >= 2)
    migrate_expr(expr.op1(), value);
  else
  {
    // A VLA's size is not constant, so the frontend leaves the value operand
    // off and clang_c_adjust::adjust_sizeof fills it in. Under
    // --clang-c-irep2-adjust-only that pass does not run, and the node would
    // be unrepresentable before anything could fix it. Computing the size here
    // is safe where deciding a shift kind was not (§72, §80): c_sizeof is a
    // pure function of the measured type, not a result of adjustment. The
    // normal pipeline adjusts first and never reaches this branch.
    const exprt sz = migrate_namespace_lookup
                       ? c_sizeof(expr.op0().type(), *migrate_namespace_lookup)
                       : nil_exprt();
    if (sz.is_nil())
    {
      log_error("sizeof node must carry a type operand and a value operand");
      abort();
    }
    migrate_expr(sz, value);
  }

  return sizeof2tc(type, value, measured);
}

/// clang_c_adjust::adjust_builtin_va_arg lowers this to a __ESBMC_va_arg call,
/// and IREP2 has no builtin_va_arg kind -- so under --clang-c-irep2-adjust-only
/// the node would die before anything could rewrite it. The lowering is a pure
/// function of the node's type and operand, which migration may compute (§72,
/// §80). The callee symbol is declared by
/// clang_c_adjust_irep2::declare_implicit_callee, and goto_convert's
/// __ESBMC_va_arg arm (builtin_functions.cpp) enforces the one-argument
/// contract and settles the operand's final shape. The normal pipeline adjusts
/// first and never reaches this function.
static expr2tc migrate_builtin_va_arg(const exprt &expr)
{
  if (expr.operands().size() != 1 || migrate_namespace_lookup == nullptr)
  {
    log_error("builtin_va_arg needs one operand and a namespace to migrate");
    abort();
  }

  const pointer_typet va_list_arg{empty_typet()};

  code_typet call_type;
  call_type.return_type() = expr.type();
  call_type.arguments().resize(1);
  call_type.arguments()[0].type() = va_list_arg;

  exprt arg = expr.op0();
  c_typecastt(*migrate_namespace_lookup).implicit_typecast(arg, va_list_arg);

  side_effect_expr_function_callt call;
  call.function() = symbol_exprt("__ESBMC_va_arg");
  call.function().type() = std::move(call_type);
  call.arguments().push_back(arg);
  call.type() = expr.type();

  expr2tc lowered;
  migrate_expr(call, lowered);
  return lowered;
}

/// The rounding mode a legacy `ieee_*` node carries. The frontends leave it
/// implicit on most of them, in which case it is the global symbol.
static expr2tc migrate_rounding_mode(const exprt &expr)
{
  expr2tc rm = symbol2tc(get_int32_type(), "c:@__ESBMC_rounding_mode");

  exprt old_rm = expr.find_expr("rounding_mode");
  if (old_rm.is_not_nil())
    migrate_expr(old_rm, rm);

  return rm;
}

/// The two-operand IEEE nodes migrate identically: an n-ary irep splices into
/// nested binaries, and the rounding mode comes from the irep's attribute when
/// it carries one. False when `expr` is not one of them.
static bool migrate_ieee_arith_2op(const exprt &expr, expr2tc &new_expr_ref)
{
  const irep_idt &id = expr.id();
  if (
    id != "ieee_add" && id != "ieee_sub" && id != "ieee_mul" &&
    id != "ieee_div" && id != "ieee_rem")
    return false;

  if (expr.operands().size() > 2)
  {
    splice_expr(expr, new_expr_ref);
    return true;
  }

  type2tc type = migrate_type(expr.type());

  expr2tc side1;
  expr2tc side2;
  convert_operand_pair(expr, side1, side2);

  /* fp.rem is exact, so no rounding mode participates for ieee_rem; the field
   * is the 2-op plumbing's and keeps the default symbol. */
  const expr2tc rm = migrate_rounding_mode(expr);

  if (id == "ieee_add")
    new_expr_ref = ieee_add2tc(type, side1, side2, rm);
  else if (id == "ieee_sub")
    new_expr_ref = ieee_sub2tc(type, side1, side2, rm);
  else if (id == "ieee_mul")
    new_expr_ref = ieee_mul2tc(type, side1, side2, rm);
  else if (id == "ieee_div")
    new_expr_ref = ieee_div2tc(type, side1, side2, rm);
  else
    new_expr_ref = ieee_rem2tc(type, side1, side2, rm);

  return true;
}

/// Bring one ternary branch to the ternary's own type.
///
/// C11 6.3.2.1p3: an array operand converts to a pointer to its first element.
/// That is not a cast of the array object, and the frontend's own conversion
/// (c_typecastt::do_typecast) spells it &a[0]; coerced as a plain typecast the
/// node reaches the encoder as typecast(array, pointer) and aborts it.
static void coerce_ternary_branch(expr2tc &branch, const type2tc &type)
{
  if (branch->type->type_id == type->type_id)
    return;

  if (is_array_type(branch->type) && is_pointer_type(type))
  {
    const array_type2t &arr = to_array_type(branch->type);
    expr2tc first = index2tc(arr.subtype, branch, gen_zero(index_type2()));
    branch = address_of2tc(arr.subtype, first);
    if (branch->type == type)
      return;
  }

  if (
    (is_struct_type(branch->type) || is_union_type(branch->type)) &&
    is_pointer_type(type))
  {
    // Object to pointer: the address of the object, as c_typecastt does
    // (c_typecast.cpp, convert_to_pointer). A plain cast of an aggregate value
    // aborts the encoder.
    branch = address_of2tc(to_pointer_type(type).subtype, branch);
    return;
  }

  branch = typecast2tc(type, branch);
}

static expr2tc coerce_to_type(const expr2tc &e, const type2tc &type)
{
  return e->type == type ? e : expr2tc(typecast2tc(type, e));
}

/// __CPROVER_{r,w,rw}_ok(p, n): the n bytes from p lie inside one live object.
/// Migrating these to `true` made every assertion over them pass vacuously --
/// CBMC refutes __CPROVER_r_ok(malloc(8), 16) and ESBMC proved it. ESBMC draws
/// no read/write distinction (it models no read-only storage), so all three get
/// the same encoding.
static expr2tc migrate_pointer_ok(const exprt &expr)
{
  assert(expr.operands().size() == 2);

  expr2tc ptr;
  expr2tc size;
  migrate_expr(expr.op0(), ptr);
  migrate_expr(expr.op1(), size);

  // The extent comes from the same intrinsic __CPROVER_OBJECT_SIZE uses, so it
  // covers heap, stack and static objects; lift_call_expressions hoists the
  // call out of this predicate once the binary is loaded.
  const typet size_t_type = expr.op1().type();
  constant_exprt kind(size_t_type);
  kind.set_value(integer2binary(
    esbmc_object_size_whole, atoi(size_t_type.width().as_string().c_str())));
  // Through void *, as CBMC's own __CPROVER_OBJECT_SIZE passes it: an
  // `&s.m` operand is otherwise sized as the member, while the offset below
  // counts from the start of s, so `__CPROVER_r_ok(&s.b, 1)` failed (#11477).
  const exprt whole = typecast_exprt(expr.op0(), pointer_typet(empty_typet()));
  expr2tc extent = invoke_intrinsic(
    "c:@F@__ESBMC_builtin_object_size", size_t_type, {whole, kind});

  // pointer_offset2t requires a signed, address-width result type -- the same
  // rule the __CPROVER_POINTER_OFFSET case follows. Taking the type from the
  // size operand instead put a void-typed pointer_offset into the formula
  // whenever CBMC's own lowering (__CPROVER_object_whole) left that operand
  // untyped, and the simplifier then built a typecast to void that aborted the
  // solver.
  const type2tc offs_type = get_int_type(config.ansi_c.address_width);
  expr2tc offset = pointer_offset2tc(offs_type, ptr);

  // not(invalid_pointer) rather than valid_object: the latter is
  // __ESBMC_alloc[obj], which symex only maintains for dynamic objects, so a
  // stack or static object reads as invalid. invalid_pointer is restricted to
  // dynamic objects and the INVALID object by construction
  // (dynamic_allocation.cpp), which is the polarity wanted here.
  // NULL is neither dynamic nor the INVALID object, so invalid_pointer does not
  // exclude it; CBMC reports it as not readable, so say so explicitly.
  expr2tc not_null = notequal2tc(ptr, gen_zero(ptr->type));

  // offset + size can wrap for a size near 2^63, so compare the size with the
  // bytes left in the object once the offset is known to lie inside it.
  expr2tc extent_s = coerce_to_type(extent, offs_type);
  expr2tc left = typecast2tc(size->type, sub2tc(offs_type, extent_s, offset));
  expr2tc in_object = and2tc(
    greaterthanequal2tc(offset, gen_zero(offs_type)),
    lessthanequal2tc(offset, extent_s));

  return and2tc(
    and2tc(not_null, not2tc(invalid_pointer2tc(ptr))),
    and2tc(in_object, lessthanequal2tc(size, left)));
}

/// cpp_new[] hides the array size in a size field. The frontend stores it under
/// "size" (size_irep); the pipeline later mirrors it into "#size" (cmt_size).
/// Under --irep2-bodies the body is migrated before that mirroring runs, so
/// "#size" is still empty -- read "size" then, or the size is silently dropped.
/// A present-but-empty irep is a third state is_not_nil() reports as present,
/// so the choice is made on the id.
static const exprt &cpp_new_size(const exprt &expr)
{
  static const exprt none = nil_exprt();
  const auto carries_size = [](const irept &i) {
    return !i.id().empty() && !i.is_nil();
  };
  if (carries_size(expr.cmt_size()))
    return static_cast<const exprt &>(expr.cmt_size());
  if (carries_size(expr.size_irep()))
    return static_cast<const exprt &>(expr.size_irep());
  return none;
}

/// The forms recognised before the id dispatch below: a nil expression, a node
/// whose operands were never converted, and a node carrying a #derived_to_base
/// marker.
///
/// That marker names whichever node is being converted, and that is almost
/// never a cast: over regression/esbmc-cpp it lands on a symbol 32474 times and
/// on a typecast 58. IREP2 has nowhere to hang a flag on an arbitrary node, so
/// it becomes a same-type typecast2t around it -- the identity -- which
/// back_typecast unwraps. Dropping it loses the base displacement and silently
/// proves false assertions (docs/roadmap/scope-clang-cpp-irep2.md §3.12).
static bool migrate_before_dispatch(const exprt &expr, expr2tc &new_expr_ref)
{
  if (expr.id() == "nil")
  {
    new_expr_ref = expr2tc();
    return true;
  }

  // A CBMC node the --binary adapter does not convert keeps its operands as
  // positional subs, where op0() would read past an empty operand list.
  if (!expr.has_operands() && !expr.get_sub().empty())
    throw "migrate expr failed: " + id2string(expr.id()) +
      " has unconverted operands";

  const irep_idt base = expr.get("#derived_to_base");
  if (base.empty() || expr.id() == exprt::typecast)
    return false;

  exprt unmarked = expr;
  unmarked.remove("#derived_to_base");
  expr2tc inner;
  migrate_expr(unmarked, inner);
  new_expr_ref = typecast2tc(inner->type, inner, base);
  return true;
}

/// The right-shift family. `lshr` and `ashr` name their kind; the Solidity
/// converter also emits a kind-less `shr` for `>>`, and IREP2 has no node for
/// it. clang_c_adjust resolves that one by the left operand's signedness before
/// anything migrates, but --clang-cpp-irep2-adjust-only replaces that pass, so
/// the resolution belongs here (docs/roadmap/scope-solidity-irep2.md §7.21).
/// The three are extracted together because migrate_expr is over the complexity
/// gate: an arm added inline fails it.
static bool migrate_right_shift(const exprt &expr, expr2tc &new_expr_ref)
{
  const irep_idt &id = expr.id();
  bool logical;
  if (id == exprt::i_lshr)
    logical = true;
  else if (id == exprt::i_ashr)
    logical = false;
  else if (id == "shr" && expr.operands().size() == 2)
  {
    // clang_c_adjust_expr resolves a kind-less shift only for a bit-vector
    // left operand and leaves any other kind-less, so do not guess one here.
    const irep_idt &op0_type = expr.op0().type().id();
    if (op0_type != typet::t_unsignedbv && op0_type != typet::t_signedbv)
      return false;
    logical = op0_type == typet::t_unsignedbv;
  }
  else
    return false;

  // n-ary lshr was spliced and ashr asserted binary before these arms merged.
  if (id == exprt::i_lshr && expr.operands().size() > 2)
  {
    splice_expr(expr, new_expr_ref);
    return true;
  }
  assert(expr.operands().size() == 2);

  const type2tc type = migrate_type(expr.type());
  expr2tc side1;
  expr2tc side2;
  convert_operand_pair(expr, side1, side2);

  new_expr_ref = logical ? expr2tc(lshr2tc(type, side1, side2))
                         : expr2tc(ashr2tc(type, side1, side2));
  return true;
}

// The parts of a cpp_delete side effect that sideeffect2t has no field for.
static void migrate_cpp_delete(const exprt &expr, std::vector<expr2tc> &args)
{
  const exprt &destructor = static_cast<const exprt &>(expr.find("destructor"));
  if (destructor.is_not_nil())
  {
    expr2tc d;
    migrate_expr(destructor, d);
    args.push_back(d);
  }

  // A replaced operator delete rides in arguments[1], mirroring the
  // allocation side (github #6494).
  const exprt &dealloc_function =
    static_cast<const exprt &>(expr.find("dealloc_function"));
  if (dealloc_function.is_not_nil())
  {
    if (args.empty())
      args.emplace_back();
    expr2tc fn;
    migrate_expr(dealloc_function, fn);
    args.push_back(fn);
  }

  // An aligned operator delete's alignment rides in arguments[2].
  const exprt &dealloc_alignment =
    static_cast<const exprt &>(expr.find("dealloc_alignment"));
  if (dealloc_alignment.is_not_nil())
  {
    expr2tc align;
    migrate_expr(dealloc_alignment, align);
    args.push_back(align);
  }
}

/// The size of an allocation and, if it asks for one, its alignment.
static void migrate_allocation(
  const exprt &expr,
  expr2tc &size,
  std::vector<expr2tc> &arguments)
{
  migrate_expr(static_cast<const exprt &>(expr.cmt_size()), size);
  const irept &align = expr.find("alloc_alignment");
  if (align.is_not_nil())
    migrate_expr(static_cast<const exprt &>(align), arguments.emplace_back());
}

// The parts of a cpp_new side effect that sideeffect2t has no field for.
static void
migrate_cpp_new(const exprt &expr, expr2tc &thesize, std::vector<expr2tc> &args)
{
  if (const exprt &sz = cpp_new_size(expr); sz.is_not_nil())
    migrate_expr(sz, thesize);

  // The new-expression's initializer lives in the "initializer" sub, not
  // in the operands. Carry it through `arguments` so the round-trip back
  // to side_effect_exprt re-attaches it; otherwise the object is left
  // default-initialised (e.g. `new int(7)` becomes `new int` → 0).
  if (expr.initializer().is_not_nil())
  {
    expr2tc init;
    migrate_expr(static_cast<const exprt &>(expr.initializer()), init);
    args.push_back(init);
  }

  // A replaced operator new (github #6494) rides in arguments[1], for the
  // same reason the initializer rides in arguments[0]: sideeffect2t has
  // fixed fields, so a named sub on the side_effect_exprt does not survive
  // the round trip. Keep slot 0 occupied so slot 1 stays meaningful.
  const exprt &alloc_function =
    static_cast<const exprt &>(expr.find("alloc_function"));
  if (alloc_function.is_not_nil())
  {
    if (args.empty())
      args.emplace_back();
    expr2tc fn;
    migrate_expr(alloc_function, fn);
    args.push_back(fn);
  }

  // Value-initialisation of the elements (github #6588) rides in
  // arguments[2], for the same reason as the two slots above.
  if (expr.get_bool("zero_initialized"))
  {
    args.resize(2);
    args.push_back(gen_true_expr());
  }

  // The braced list's filler, for elements past the list, rides in
  // arguments[3].
  const exprt &filler = static_cast<const exprt &>(expr.find("array_filler"));
  if (filler.is_not_nil())
  {
    args.resize(3);
    expr2tc f;
    migrate_expr(filler, f);
    args.push_back(f);
  }

  // An array placement new's address rides in arguments[4].
  const exprt &placement = static_cast<const exprt &>(expr.find("placement"));
  if (placement.is_not_nil())
  {
    args.resize(4);
    expr2tc place;
    migrate_expr(placement, place);
    args.push_back(place);
  }

  // A user-placement operator new's placement arguments ride in
  // arguments[5] onwards.
  const exprt &alloc_args =
    static_cast<const exprt &>(expr.find("alloc_arguments"));
  if (alloc_args.is_not_nil())
  {
    args.resize(5);
    for (const exprt &a : alloc_args.operands())
    {
      expr2tc arg;
      migrate_expr(a, arg);
      args.push_back(arg);
    }
  }
}

// Kani pads a union variant into `{ v: T, v_padding: <N-byte bv> }` but
// initialises the union with the bare T: wrap it, padding left free.
static void wrap_padded_union_member(
  const type2tc &type,
  const irep_idt &component,
  std::vector<expr2tc> &members)
{
  if (!is_union_type(type) || members.size() != 1)
    return;
  const auto n = struct_union_get_component_number(type, component);
  if (!n || !is_struct_type(to_union_type(type).members[*n]))
    return;
  const struct_type2t &padded = to_struct_type(to_union_type(type).members[*n]);
  if (padded.members.empty() || padded.members[0] != members[0]->type)
    return;

  std::vector<expr2tc> fields{members[0]};
  for (size_t i = 1; i < padded.members.size(); ++i)
    fields.push_back(gen_nondet(padded.members[i]));
  members[0] = constant_struct2tc(to_union_type(type).members[*n], fields);
}

static bool is_all_zero_bytes(const expr2tc &e)
{
  if (is_constant_int2t(e))
    return to_constant_int2t(e).value.is_zero();
  if (is_constant_floatbv2t(e))
  {
    const ieee_floatt &f = to_constant_floatbv2t(e).value;
    return f.is_zero() && !f.get_sign();
  }
  if (
    !is_constant_struct2t(e) && !is_constant_union2t(e) &&
    !is_constant_array2t(e) && !is_constant_vector2t(e))
    return false;
  bool zero = true;
  e->foreach_operand(
    [&zero](const expr2tc &op) { zero = zero && is_all_zero_bytes(op); });
  return zero;
}

// CBMC initialises a union through a member other than its first as a
// byte_update of the zero union at offset 0; a union constant of that member
// keeps the value whole, which a pointer member needs for its value set.
static expr2tc union_member_update(
  const type2tc &type,
  const expr2tc &source,
  const expr2tc &offs,
  const expr2tc &update)
{
  if (
    !is_union_type(type) || !is_all_zero_bytes(source) ||
    !is_constant_int2t(offs) || !to_constant_int2t(offs).value.is_zero())
    return expr2tc();

  const union_type2t &u = to_union_type(type);
  for (size_t i = 0; i < u.members.size(); ++i)
    if (u.members[i] == update->type)
      return constant_union2tc(
        type, u.member_names[i], std::vector<expr2tc>{update});
  return expr2tc();
}

// ESBMC's byte_update2t writes one byte; a CBMC byte_update writes all of
// update's bytes from offs on, so it is lowered to one byte_update2t per byte.
static expr2tc byte_update_bytes(
  const type2tc &type,
  expr2tc result,
  const expr2tc &offs,
  const expr2tc &update,
  bool big_endian)
{
  if (is_array_type(update))
  {
    const array_type2t &arr = to_array_type(update->type);
    const BigInt elem_size = type_byte_size(arr.subtype);
    const BigInt n = to_constant_int2t(arr.array_size).value;
    for (BigInt i = 0; i < n; ++i)
      result = byte_update_bytes(
        type,
        result,
        add2tc(offs->type, offs, constant_int2tc(offs->type, i * elem_size)),
        index2tc(arr.subtype, update, gen_ulong(i.to_uint64())),
        big_endian);
    return result;
  }

  const unsigned width = update->type->get_width();
  if (width == 8 && is_bv_type(update))
    return byte_update2tc(type, result, offs, update, big_endian);
  if (width % 8 != 0)
    throw std::string(
      "byte_update of a value that is not a whole number of bytes");

  for (unsigned i = 0; i < width / 8; ++i)
  {
    const expr2tc offs_i =
      add2tc(offs->type, offs, constant_int2tc(offs->type, BigInt(i)));
    const expr2tc byte = byte_extract2tc(
      get_uint8_type(),
      update,
      constant_int2tc(offs->type, BigInt(i)),
      big_endian);
    result = byte_update2tc(type, result, offs_i, byte, big_endian);
  }
  return result;
}

static expr2tc migrate_byte_update(
  const type2tc &type,
  const expr2tc &source,
  const expr2tc &offs,
  const expr2tc &update,
  bool big_endian)
{
  const expr2tc whole = union_member_update(type, source, offs, update);
  return is_nil_expr(whole)
           ? byte_update_bytes(type, source, offs, update, big_endian)
           : whole;
}

void migrate_expr(const exprt &expr, expr2tc &new_expr_ref)
{
  const migrate_stack_guardt stack_guard;
  enforce_migrate_stack_budget(stack_guard);

  type2tc type;

  if (migrate_before_dispatch(expr, new_expr_ref))
    return;

  if (expr.id() == irept::id_symbol)
  {
    type = migrate_type(expr.type());
    new_expr_ref = sym_name_to_symbol(expr.identifier(), type);
    return;
  }

  if (expr.id() == "nondet_symbol")
  {
    type = migrate_type(expr.type());
    new_expr_ref = symbol2tc(type, "nondet$" + expr.identifier().as_string());
    return;
  }

  if (expr.id() == "builtin_va_arg")
  {
    new_expr_ref = migrate_builtin_va_arg(expr);
    return;
  }

  if (expr.id() == "sizeof")
  {
    new_expr_ref = migrate_sizeof(expr);
    return;
  }

  if (
    expr.id() == irept::id_constant && expr.type().id() != typet::t_pointer &&
    expr.type().id() != typet::t_bool && expr.type().id() != "c_enum" &&
    expr.type().id() != typet::t_fixedbv &&
    expr.type().id() != typet::t_floatbv &&
    expr.type().id() != typet::t_array && expr.type().id() != typet::t_vector)
  {
    type = migrate_type(expr.type());

    bool is_signed = false;
    if (type->type_id == type2t::signedbv_id)
      is_signed = true;

    BigInt val = binary2bigint(expr.value(), is_signed);

    new_expr_ref = constant_int2tc(type, val, expr.cformat());
    return;
  }

  if (expr.id() == irept::id_constant && expr.type().id() == "c_enum")
  {
    type = migrate_type(expr.type());

    uint64_t enumval = atoi(expr.value().as_string().c_str());

    new_expr_ref = constant_int2tc(type, BigInt(enumval), expr.cformat());
    return;
  }

  if (expr.id() == irept::id_constant && expr.type().id() == typet::t_bool)
  {
    std::string theval = expr.value().as_string();
    if (theval == "true")
      new_expr_ref = gen_true_expr();
    else
      new_expr_ref = gen_false_expr();
    return;
  }

  if (
    expr.id() == irept::id_constant && expr.type().id() == typet::t_pointer &&
    expr.value() == "NULL")
  {
    // Null is a symbol with pointer type.
    type = migrate_type(expr.type());

    new_expr_ref = symbol2tc(type, std::string("NULL"));
    return;
  }

  if (expr.id() == irept::id_constant && expr.type().id() == typet::t_fixedbv)
  {
    type = migrate_type(expr.type());

    fixedbvt bv(to_constant_expr(expr));

    new_expr_ref = constant_fixedbv2tc(bv);
    return;
  }

  if (expr.id() == irept::id_constant && expr.type().id() == typet::t_floatbv)
  {
    type = migrate_type(expr.type());

    ieee_floatt bv(to_constant_expr(expr));

    new_expr_ref = constant_floatbv2tc(bv, expr.cformat());
    return;
  }

  if (expr.id() == exprt::typecast)
  {
    assert(!expr.op0().id_string().empty());
    type = migrate_type(expr.type());

    expr2tc old_expr;
    migrate_expr(expr.op0(), old_expr);

    const expr2tc rounding_mode = migrate_rounding_mode(expr);

    // The base-conversion markers the adjust passes dispatch on. They are set
    // by the converter and consumed by clang_c_adjust; an IREP2 pass reading
    // the cast has no other way to know a displacement is owed
    // (docs/roadmap/scope-clang-cpp-irep2.md §3.12).
    new_expr_ref = typecast2tc(
      type,
      old_expr,
      rounding_mode,
      expr.get("#derived_to_base"),
      expr.get_bool("#base_to_derived"));
    return;
  }

  if (expr.id() == "bitcast")
  {
    assert(!expr.op0().id_string().empty());
    type = migrate_type(expr.type());

    expr2tc old_expr;
    migrate_expr(expr.op0(), old_expr);

    new_expr_ref = bitcast2tc(type, old_expr);
    return;
  }

  if (expr.id() == "nearbyint")
  {
    assert(!expr.op0().id_string().empty());
    type = migrate_type(expr.type());

    expr2tc old_expr;
    migrate_expr(expr.op0(), old_expr);

    const expr2tc rounding_mode = migrate_rounding_mode(expr);

    new_expr_ref = nearbyint2tc(type, old_expr, rounding_mode);
    return;
  }

  if (expr.id() == typet::t_struct)
  {
    type = migrate_type(expr.type());

    std::vector<expr2tc> members;
    forall_operands (it, expr)
    {
      expr2tc new_ref;
      migrate_expr(*it, new_ref);

      members.push_back(new_ref);
    }

    new_expr_ref = constant_struct2tc(type, members);
    return;
  }

  if (expr.id() == typet::t_union)
  {
    type = migrate_type(expr.type());

    std::vector<expr2tc> members;
    forall_operands (it, expr)
    {
      expr2tc new_ref;
      migrate_expr(*it, new_ref);

      members.push_back(new_ref);
    }

    wrap_padded_union_member(type, expr.component_name(), members);

    new_expr_ref = constant_union2tc(type, expr.component_name(), members);
    return;
  }

  if (expr.id() == "string-constant")
  {
    irep_idt thestring = expr.value();
    typet thetype = expr.type();
    assert(thetype.add(typet::a_size).id() == irept::id_constant);
    type2tc t = migrate_type(thetype);

    const irep_idt &kind1 = expr.get("kind");

    auto kind2 = kind1 == string_constantt::k_wide ? constant_string_kindt::WIDE
                 : kind1 == string_constantt::k_unicode
                   ? constant_string_kindt::UNICODE
                   : constant_string_kindt::DEFAULT;

    new_expr_ref = constant_string2tc(t, thestring, kind2);
    return;
  }

  if (
    (expr.id() == irept::id_constant && expr.type().id() == typet::t_array) ||
    (expr.id() == irept::id_constant && expr.type().id() == typet::t_vector) ||
    expr.id() == typet::t_array || expr.id() == typet::t_vector)
  {
    // Fixed size array.
    type = migrate_type(expr.type());

    std::vector<expr2tc> members;
    forall_operands (it, expr)
    {
      expr2tc new_ref;
      migrate_expr(*it, new_ref);

      members.push_back(new_ref);
    }

    if (
      (expr.id() == irept::id_constant && expr.type().id() == typet::t_array) ||
      expr.id() == typet::t_array)
      new_expr_ref = constant_array2tc(type, members);
    else
      new_expr_ref = constant_vector2tc(type, members);
    return;
  }

  if (expr.id() == exprt::arrayof)
  {
    type = migrate_type(expr.type());

    assert(expr.operands().size() == 1);
    expr2tc new_value;
    migrate_expr(expr.op0(), new_value);

    new_expr_ref = constant_array_of2tc(type, new_value);
    return;
  }

  if (expr.id() == exprt::i_if)
  {
    type = migrate_type(expr.type());

    expr2tc cond;
    expr2tc true_val;
    expr2tc false_val;
    migrate_expr(expr.op0(), cond);
    migrate_expr(expr.op1(), true_val);
    migrate_expr(expr.op2(), false_val);

    // A legacy ternary used as a discarded statement -- notably the C `assert`
    // idiom `cond ? 0 : __assert_fail()` -- carries a void (empty) result type
    // with branch types that differ from it and from each other. if2t requires
    // both branches to share the result type's kind, so coerce any branch whose
    // type id diverges. The conditional's value is discarded, so the cast is
    // semantics-preserving and the round-trip stays equivalent. Well-typed
    // ternaries already have matching branch types, so no cast is added on the
    // common path. Matching on type_id (not full structural type) keeps this to
    // exactly the cases the if2t invariant rejects.
    coerce_ternary_branch(true_val, type);
    coerce_ternary_branch(false_val, type);

    new_expr_ref = if2tc(type, cond, true_val, false_val, expr.location());
    return;
  }

  if (expr.id() == exprt::equality)
  {
    expr2tc side1;
    expr2tc side2;

    convert_operand_pair(expr, side1, side2);

    new_expr_ref = equality2tc(side1, side2);
    return;
  }

  if (expr.id() == exprt::notequal)
  {
    expr2tc side1;
    expr2tc side2;

    convert_operand_pair(expr, side1, side2);

    new_expr_ref = notequal2tc(side1, side2);
    return;
  }

  if (expr.id() == exprt::i_lt)
  {
    expr2tc side1;
    expr2tc side2;

    convert_operand_pair(expr, side1, side2);

    new_expr_ref = lessthan2tc(side1, side2);
    return;
  }

  if (expr.id() == exprt::i_gt)
  {
    expr2tc side1;
    expr2tc side2;
    migrate_expr(expr.op0(), side1);
    migrate_expr(expr.op1(), side2);

    new_expr_ref = greaterthan2tc(side1, side2);
    return;
  }

  if (expr.id() == exprt::i_le)
  {
    expr2tc side1;
    expr2tc side2;

    convert_operand_pair(expr, side1, side2);

    new_expr_ref = lessthanequal2tc(side1, side2);
    return;
  }

  if (expr.id() == exprt::i_cmp_three_way)
  {
    expr2tc side1;
    expr2tc side2;
    convert_operand_pair(expr, side1, side2);
    type2tc t = migrate_type(expr.type());
    new_expr_ref = cmp_three_way2tc(t, side1, side2);
    return;
  }

  if (expr.id() == exprt::i_ge)
  {
    expr2tc side1;
    expr2tc side2;

    convert_operand_pair(expr, side1, side2);

    new_expr_ref = greaterthanequal2tc(side1, side2);
    return;
  }

  if (expr.id() == exprt::i_not)
  {
    assert(expr.type().id() == typet::t_bool);
    expr2tc theval;
    migrate_expr(expr.op0(), theval);

    new_expr_ref = not2tc(theval);
    return;
  }

  if (expr.id() == exprt::i_and)
  {
    assert(expr.type().id() == typet::t_bool);
    expr2tc side1;
    expr2tc side2;
    if (expr.operands().size() > 2)
    {
      splice_expr(expr, new_expr_ref);
      return;
    }

    convert_operand_pair(expr, side1, side2);

    new_expr_ref = and2tc(side1, side2);
    return;
  }

  if (expr.id() == exprt::i_or)
  {
    assert(expr.type().id() == typet::t_bool);
    expr2tc side1;
    expr2tc side2;

    if (expr.operands().size() > 2)
    {
      splice_expr(expr, new_expr_ref);
      return;
    }

    convert_operand_pair(expr, side1, side2);

    new_expr_ref = or2tc(side1, side2);
    return;
  }

  if (expr.id() == exprt::i_xor)
  {
    assert(expr.type().id() == typet::t_bool);
    assert(expr.operands().size() == 2);
    expr2tc side1;
    expr2tc side2;

    convert_operand_pair(expr, side1, side2);

    new_expr_ref = xor2tc(side1, side2);
    return;
  }

  if (expr.id() == exprt::implies)
  {
    assert(expr.type().id() == typet::t_bool);
    assert(expr.operands().size() == 2);
    expr2tc side1;
    expr2tc side2;

    convert_operand_pair(expr, side1, side2);

    new_expr_ref = implies2tc(side1, side2);
    return;
  }

  if (expr.id() == exprt::i_bitand)
  {
    type = migrate_type(expr.type());

    expr2tc side1;
    expr2tc side2;
    if (expr.operands().size() > 2)
    {
      splice_expr(expr, new_expr_ref);
      return;
    }

    convert_operand_pair(expr, side1, side2);

    new_expr_ref = bitand2tc(type, side1, side2);
    return;
  }

  if (expr.id() == exprt::i_bitor)
  {
    type = migrate_type(expr.type());

    expr2tc side1;
    expr2tc side2;
    if (expr.operands().size() > 2)
    {
      splice_expr(expr, new_expr_ref);
      return;
    }

    convert_operand_pair(expr, side1, side2);

    new_expr_ref = bitor2tc(type, side1, side2);
    return;
  }

  if (expr.id() == exprt::i_bitxor)
  {
    type = migrate_type(expr.type());

    expr2tc side1;
    expr2tc side2;
    if (expr.operands().size() > 2)
    {
      splice_expr(expr, new_expr_ref);
      return;
    }

    convert_operand_pair(expr, side1, side2);

    new_expr_ref = bitxor2tc(type, side1, side2);
    return;
  }

  if (expr.id() == exprt::i_bitnot)
  {
    type = migrate_type(expr.type());

    assert(expr.operands().size() == 1);
    expr2tc value;
    migrate_expr(expr.op0(), value);

    new_expr_ref = bitnot2tc(type, value);
    return;
  }

  if (expr.id() == "unary-")
  {
    type = migrate_type(expr.type());

    expr2tc theval;
    migrate_expr(expr.op0(), theval);

    new_expr_ref = neg2tc(type, theval);
    return;
  }

  if (expr.id() == exprt::abs)
  {
    type = migrate_type(expr.type());

    expr2tc theval;
    migrate_expr(expr.op0(), theval);

    new_expr_ref = abs2tc(type, theval);
    return;
  }

  if (expr.id() == exprt::plus)
  {
    type = migrate_type(expr.type());

    expr2tc side1;
    expr2tc side2;
    if (expr.operands().size() > 2)
    {
      splice_expr(expr, new_expr_ref);
      return;
    }

    convert_operand_pair(expr, side1, side2);
    decay_array_operand(side1);
    decay_array_operand(side2);

    new_expr_ref = add2tc(type, side1, side2);
    return;
  }

  if (expr.id() == exprt::minus)
  {
    type = migrate_type(expr.type());

    if (expr.operands().size() > 2)
    {
      splice_expr(expr, new_expr_ref);
      return;
    }

    expr2tc side1;
    expr2tc side2;
    convert_operand_pair(expr, side1, side2);
    decay_array_operand(side1);
    decay_array_operand(side2);

    new_expr_ref = sub2tc(type, side1, side2);
    return;
  }

  if (expr.id() == exprt::mult)
  {
    type = migrate_type(expr.type());

    if (expr.operands().size() > 2)
    {
      splice_expr(expr, new_expr_ref);
      return;
    }

    expr2tc side1;
    expr2tc side2;
    convert_operand_pair(expr, side1, side2);

    new_expr_ref = mul2tc(type, side1, side2);
    return;
  }

  if (expr.id() == exprt::div)
  {
    type = migrate_type(expr.type());

    assert(expr.operands().size() == 2);

    expr2tc side1;
    expr2tc side2;
    convert_operand_pair(expr, side1, side2);

    new_expr_ref = div2tc(type, side1, side2);
    return;
  }

  if (migrate_ieee_arith_2op(expr, new_expr_ref))
    return;

  if (expr.id() == "ieee_fma")
  {
    type = migrate_type(expr.type());

    expr2tc v1;
    expr2tc v2;
    expr2tc v3;
    migrate_expr(expr.op0(), v1);
    migrate_expr(expr.op1(), v2);
    migrate_expr(expr.op2(), v3);

    const expr2tc rm = migrate_rounding_mode(expr);

    new_expr_ref = ieee_fma2tc(type, v1, v2, v3, rm);
    return;
  }

  if (expr.id() == "ieee_sqrt")
  {
    type = migrate_type(expr.type());

    expr2tc value;
    migrate_expr(expr.op0(), value);

    const expr2tc rm = migrate_rounding_mode(expr);

    new_expr_ref = ieee_sqrt2tc(type, value, rm);
    return;
  }

  if (expr.id() == exprt::mod)
  {
    type = migrate_type(expr.type());

    assert(expr.operands().size() == 2);

    expr2tc side1;
    expr2tc side2;
    convert_operand_pair(expr, side1, side2);

    new_expr_ref = modulus2tc(type, side1, side2);
    return;
  }

  if (migrate_right_shift(expr, new_expr_ref))
    return;

  if (expr.id() == exprt::i_shl)
  {
    type = migrate_type(expr.type());

    assert(expr.operands().size() == 2);

    expr2tc side1;
    expr2tc side2;
    convert_operand_pair(expr, side1, side2);

    new_expr_ref = shl2tc(type, side1, side2);
    return;
  }

  if (expr.id() == "pointer_offset")
  {
    type = migrate_type(expr.type());

    expr2tc theval;
    migrate_expr(expr.op0(), theval);

    // pointer_offset2t requires a signed, address-width result type. CBMC
    // goto binaries may declare __CPROVER_POINTER_OFFSET as an unsigned,
    // size_t-like type, so build the intrinsic with the canonical signed
    // type and cast back to the declared type when they differ (mirroring
    // the construction in smt_memspace.cpp).
    type2tc offs_type = get_int_type(config.ansi_c.address_width);
    expr2tc offs = pointer_offset2tc(offs_type, theval);
    new_expr_ref = (type == offs_type) ? offs : typecast2tc(type, offs);
    return;
  }

  if (expr.id() == "pointer_object")
  {
    type = migrate_type(expr.type());

    expr2tc theval;
    migrate_expr(expr.op0(), theval);

    new_expr_ref = pointer_object2tc(type, theval);
    return;
  }

  if (expr.id() == exprt::id_address_of)
  {
    assert(expr.type().id() == typet::t_pointer);

    type = migrate_type(expr.type().subtype());

    expr2tc theval;
    migrate_expr(expr.op0(), theval);

    /* The pointer is built from the pointee, so without carrying the spelling
     * across an `&x` typed `T&` migrates to a plain pointer even when
     * migrate_type0()'s pointer arm is doing its job. */
    new_expr_ref = address_of2tc(
      type, theval, expr.implicit(), pointer_ref_kind(expr.type()));
    return;
  }

  if (
    expr.id() == "byte_extract_little_endian" ||
    expr.id() == "byte_extract_big_endian")
  {
    type = migrate_type(expr.type());

    assert(expr.operands().size() == 2);

    expr2tc side1;
    expr2tc side2;
    convert_operand_pair(expr, side1, side2);

    bool big_endian = (expr.id() == "byte_extract_big_endian") ? true : false;

    new_expr_ref = byte_extract2tc(type, side1, side2, big_endian);
    return;
  }

  if (
    expr.id() == "byte_update_little_endian" ||
    expr.id() == "byte_update_big_endian")
  {
    type = migrate_type(expr.type());

    assert(expr.operands().size() == 3);

    expr2tc sourceval;
    expr2tc offs;
    convert_operand_pair(expr, sourceval, offs);

    expr2tc update;
    migrate_expr(expr.op2(), update);

    bool big_endian = (expr.id() == "byte_update_big_endian") ? true : false;

    new_expr_ref =
      migrate_byte_update(type, sourceval, offs, update, big_endian);
    return;
  }

  if (expr.id() == "with")
  {
    type = migrate_type(expr.type());

    expr2tc sourcedata;
    expr2tc idx;
    migrate_expr(expr.op0(), sourcedata);

    if (expr.op1().id() == "member_name")
    {
      const irep_idt &name = expr.op1().get_string("component_name");
      idx = constant_string2tc(
        array_type2tc(get_uint8_type(), gen_ulong(name.size() + 1), false),
        name,
        constant_string_kindt::DEFAULT);
    }
    else
    {
      migrate_expr(expr.op1(), idx);
    }

    expr2tc update;
    migrate_expr(expr.op2(), update);

    new_expr_ref = with2tc(type, sourcedata, idx, update);
    return;
  }

  if (expr.id() == exprt::member)
  {
    type = migrate_type(expr.type());

    expr2tc sourcedata;
    migrate_expr(expr.op0(), sourcedata);

    new_expr_ref = member2tc(type, sourcedata, expr.component_name());
    return;
  }

  if (expr.id() == exprt::member_ref)
  {
    type = migrate_type(expr.type());

    new_expr_ref = member_ref2tc(type, expr.component_name());
    return;
  }

  if (expr.id() == exprt::ptr_mem)
  {
    type = migrate_type(expr.type());
    expr2tc source;
    expr2tc pointer;
    convert_operand_pair(expr, source, pointer);

    new_expr_ref = ptr_mem2tc(type, source, pointer);
    return;
  }

  if (expr.id() == exprt::index)
  {
    type = migrate_type(expr.type());

    assert(expr.operands().size() == 2);
    expr2tc source;
    expr2tc index;
    convert_operand_pair(expr, source, index);

    new_expr_ref = index2tc(type, source, index);
    return;
  }

  if (expr.id() == "memory-leak")
  {
    // Memory leaks are in fact selects/indexes.
    type = migrate_type(expr.type());

    assert(expr.operands().size() == 2);
    assert(expr.type().id() == typet::t_bool);
    expr2tc source;
    expr2tc index;
    convert_operand_pair(expr, source, index);

    new_expr_ref = index2tc(type, source, index);
    return;
  }

  if (expr.id() == exprt::isnan)
  {
    assert(expr.operands().size() == 1);

    expr2tc val;
    migrate_expr(expr.op0(), val);

    new_expr_ref = isnan2tc(val);
    return;
  }

  if (expr.id() == irept::a_width)
  {
    assert(expr.operands().size() == 1);
    type = migrate_type(expr.type());

    uint64_t thewidth = type->get_width();
    type2tc inttype = unsignedbv_type2tc(config.ansi_c.int_width);
    new_expr_ref = constant_int2tc(inttype, BigInt(thewidth));
    return;
  }

  if (expr.id() == "same-object")
  {
    assert(expr.operands().size() == 2);
    assert(expr.type().id() == typet::t_bool);
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);

    new_expr_ref = same_object2tc(op0, op1);
    return;
  }

  if (expr.id() == "invalid-object")
  {
    assert(expr.type().id() == "pointer");
    type2tc pointertype = pointer_type2tc(get_empty_type());
    new_expr_ref = symbol2tc(pointertype, "INVALID");
    return;
  }

  if (expr.id() == "unary+")
  {
    migrate_expr(expr.op0(), new_expr_ref);
    return;
  }

  if (expr.id() == "overflow-+")
  {
    assert(expr.type().id() == typet::t_bool);
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    expr2tc add = add2tc(op0->type, op0, op1); // XXX type?
    new_expr_ref = overflow2tc(add);
    return;
  }

  if (expr.id() == "overflow--")
  {
    assert(expr.type().id() == typet::t_bool);
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    expr2tc sub = sub2tc(op0->type, op0, op1); // XXX type?
    new_expr_ref = overflow2tc(sub);
    return;
  }

  if (expr.id() == "overflow-*")
  {
    assert(expr.type().id() == typet::t_bool);
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    expr2tc mul = mul2tc(op0->type, op0, op1); // XXX type?
    new_expr_ref = overflow2tc(mul);
    return;
  }

  if (expr.id() == "overflow-/")
  {
    assert(expr.type().id() == typet::t_bool);
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    expr2tc div = div2tc(op0->type, op0, op1); // XXX type?
    new_expr_ref = overflow2tc(div);
    return;
  }

  if (expr.id() == "overflow-mod")
  {
    assert(expr.type().id() == typet::t_bool);
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    expr2tc mod = modulus2tc(op0->type, op0, op1); // XXX type?
    new_expr_ref = overflow2tc(mod);
    return;
  }

  if (expr.id() == "overflow-shl")
  {
    assert(expr.type().id() == typet::t_bool);
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    expr2tc shl = shl2tc(op0->type, op0, op1); // XXX type?
    new_expr_ref = overflow2tc(shl);
    return;
  }

  if (has_prefix(expr.id_string(), "overflow-typecast-"))
  {
    unsigned bits = atoi(expr.id_string().c_str() + 18);
    expr2tc operand;
    migrate_expr(expr.op0(), operand);
    new_expr_ref = overflow_cast2tc(operand, bits);
    return;
  }

  if (expr.id() == "overflow-unary-")
  {
    assert(expr.type().id() == typet::t_bool);
    expr2tc operand;
    migrate_expr(expr.op0(), operand);
    new_expr_ref = overflow_neg2tc(operand);
    return;
  }

  if (expr.id() == "unknown")
  {
    type = migrate_type(expr.type());
    new_expr_ref = unknown2tc(type);
    return;
  }

  if (expr.id() == "invalid")
  {
    type = migrate_type(expr.type());
    new_expr_ref = invalid2tc(type);
    return;
  }

  if (expr.id() == "NULL-object")
  {
    type = migrate_type(expr.type());
    new_expr_ref = null_object2tc(type);
    return;
  }

  if (expr.id() == "dynamic_object")
  {
    type = migrate_type(expr.type());
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);

    bool invalid = false;
    bool unknown = false;
    if (is_constant_bool2t(op1))
    {
      invalid = to_constant_bool2t(op1).value;
    }
    else
    {
      assert(expr.op1().id() == "unknown");
      unknown = true;
    }

    new_expr_ref = dynamic_object2tc(type, op0, invalid, unknown);
    return;
  }

  if (expr.id() == irept::id_dereference)
  {
    type = migrate_type(expr.type());
    expr2tc op0;
    migrate_expr(expr.op0(), op0);
    new_expr_ref = dereference2tc(type, op0);
    return;
  }

  if (expr.id() == "valid_object")
  {
    expr2tc op0;
    migrate_expr(expr.op0(), op0);
    new_expr_ref = valid_object2tc(op0);
    return;
  }

  if (expr.id() == "races_check")
  {
    expr2tc op0;
    migrate_expr(expr.op0(), op0);
    new_expr_ref = races_check2tc(op0);
    return;
  }

  if (expr.id() == "isnone")
  {
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    new_expr_ref = isnone2tc(op0, op1);
    return;
  }

  if (handle_introspection_expr(expr, new_expr_ref))
  {
    // handled
    return;
  }

  if (expr.id() == "capability_base")
  {
    expr2tc op0;
    migrate_expr(expr.op0(), op0);
    new_expr_ref = capability_base2tc(op0);
    return;
  }

  if (expr.id() == "capability_top")
  {
    expr2tc op0;
    migrate_expr(expr.op0(), op0);
    new_expr_ref = capability_top2tc(op0);
    return;
  }

  if (expr.id() == "deallocated_object")
  {
    expr2tc op0;
    migrate_expr(expr.op0(), op0);
    new_expr_ref = deallocated_obj2tc(op0);
    return;
  }

  if (expr.id() == "dynamic_size")
  {
    expr2tc op0;
    migrate_expr(expr.op0(), op0);
    new_expr_ref = dynamic_size2tc(op0);
    return;
  }

  if (expr.id() == "sideeffect")
  {
    // Assignment side-effects: "assign", "assign+", "assign-", etc.
    // Emitted by the Clang C frontend for assignment expressions used as
    // statements (x = y) and compound-assignment operators (x += y, ...).
    // These have exactly two operands: lhs and rhs.
    const irep_idt &stmt = expr.statement();
    if (
      stmt == "assign" || stmt == "assign+" || stmt == "assign-" ||
      stmt == "assign*" || stmt == "assign_div" || stmt == "assign_mod" ||
      stmt == "assign_shl" || stmt == "assign_shr" || stmt == "assign_ashr" ||
      stmt == "assign_lshr" || stmt == "assign_bitand" ||
      stmt == "assign_bitxor" || stmt == "assign_bitor")
    {
      assert(expr.operands().size() == 2);
      expr2tc lhs;
      expr2tc rhs;
      migrate_expr(expr.op0(), lhs);
      migrate_expr(expr.op1(), rhs);
      new_expr_ref = sideeffect_assign2tc(
        migrate_type(expr.type()),
        stmt,
        lhs,
        rhs,
        expr.location(),
        expr.op0().get_bool("#member_init"));
      return;
    }

    expr2tc operand;
    expr2tc thesize;
    std::vector<expr2tc> args;
    if (
      expr.statement() != "nondet" && expr.statement() != "cpp_new" &&
      expr.statement() != "cpp_new[]" && expr.statement() != "cpp-throw" &&
      expr.statement() != "temporary_object")
      migrate_expr(expr.op0(), operand);

    if (expr.statement() == "cpp_new" || expr.statement() == "cpp_new[]")
      migrate_cpp_new(expr, thesize, args);
    else if (
      expr.statement() == "malloc" || expr.statement() == "realloc" ||
      expr.statement() == "alloca" || expr.statement() == "va_arg")
      // Only the allocation side-effects carry a "#size" (cpp_new is handled
      // above). The other non-allocation forms (increment/decrement,
      // statement_expression, gcc_conditional, cpp_delete, ...) leave "#size"
      // empty; reading it would migrate an empty exprt and abort. This surfaces
      // under --irep2-bodies when a side-effect appears in a type's size
      // expression (e.g. the VLA dimension `b[++a]`), migrated before
      // goto_convert lowers it. `thesize` stays nil there, which is correct.
      migrate_allocation(expr, thesize, args);

    type2tc cmt_type =
      migrate_type(static_cast<const typet &>(expr.cmt_type()));
    type2tc plaintype = migrate_type(expr.type());

    sideeffect2t::allockind t;
    if (expr.statement() == "malloc")
      t = sideeffect2t::allockind::malloc;
    else if (expr.statement() == "realloc")
      t = sideeffect2t::allockind::realloc;
    else if (expr.statement() == "alloca")
      t = sideeffect2t::allockind::alloca;
    else if (expr.statement() == "cpp_new")
      t = sideeffect2t::allockind::cpp_new;
    else if (expr.statement() == "cpp_new[]")
      t = sideeffect2t::allockind::cpp_new_arr;
    else if (expr.statement() == "nondet")
      t = sideeffect2t::allockind::nondet;
    else if (expr.statement() == "va_arg")
      t = sideeffect2t::allockind::va_arg;
    else if (expr.statement() == "function_call")
    {
      t = sideeffect2t::allockind::function_call;
      const exprt &arguments = expr.op1();
      forall_operands (it, arguments)
      {
        args.emplace_back();
        migrate_expr(*it, args.back());
      }
    }
    else if (expr.statement() == "printf")
    {
      for (auto const &it : expr.operands())
      {
        expr2tc tmp_op;
        migrate_expr(it, tmp_op);
        args.push_back(tmp_op);
      }

      if (expr.base_name().empty())
        assert(!"No base_name for code_printf2t");
      new_expr_ref = code_printf2tc(
        args, printf_kind_from_name(expr.base_name()), expr.location());
      return;
    }
    else if (expr.statement() == "printf2")
    {
      t = sideeffect2t::allockind::printf2;
      for (auto const &it : expr.operands())
      {
        expr2tc tmp_op;
        migrate_expr(it, tmp_op);
        args.push_back(tmp_op);
      }
    }
    else if (expr.statement() == "preincrement")
    {
      t = sideeffect2t::allockind::preincrement;
      migrate_expr(expr.op0(), new_expr_ref);
    }
    else if (expr.statement() == "postincrement")
    {
      t = sideeffect2t::allockind::postincrement;
      migrate_expr(expr.op0(), new_expr_ref);
    }
    else if (expr.statement() == "predecrement")
    {
      t = sideeffect2t::allockind::predecrement;
      migrate_expr(expr.op0(), new_expr_ref);
    }
    else if (expr.statement() == "postdecrement")
    {
      t = sideeffect2t::allockind::postdecrement;
      migrate_expr(expr.op0(), new_expr_ref);
    }
    else if (expr.statement() == "old_snapshot")
    {
      // __ESBMC_old() in function contracts
      t = sideeffect2t::allockind::old_snapshot;
      migrate_expr(expr.op0(), new_expr_ref);
    }
    else if (expr.statement() == "assigns_target")
    {
      // __ESBMC_assigns() in function contracts
      t = sideeffect2t::allockind::assigns_target;
      migrate_expr(expr.op0(), new_expr_ref);
    }
    else if (expr.statement() == "statement_expression")
      t = sideeffect2t::allockind::statement_expression;
    else if (expr.statement() == "gcc_conditional_expression")
    {
      // GNU `a ?: b`: op0 is the condition (already migrated into `operand`
      // above), op1 is the false-branch expression. Carry op1 in `arguments`
      // so goto_convert's remove_gcc_conditional_expression sees both after
      // the round-trip.
      t = sideeffect2t::allockind::gcc_conditional_expression;
      expr2tc else_op;
      migrate_expr(expr.op1(), else_op);
      args.push_back(else_op);
    }
    else if (
      expr.statement() == "cpp_delete" || expr.statement() == "cpp_delete[]")
    {
      // C++ `delete`/`delete[]` in expression position (side_effect form).
      // op0 (the pointer) is already migrated into `operand` above. The C++
      // adjust phase attaches a `destructor` call (a code_function_call with a
      // `new_object` placeholder); carry it through `arguments` so the
      // round-trip back to side_effect_exprt lets remove_cpp_delete re-emit it.
      t = expr.statement() == "cpp_delete"
            ? sideeffect2t::allockind::cpp_delete
            : sideeffect2t::allockind::cpp_delete_array;
      migrate_cpp_delete(expr, args);
    }
    else if (expr.statement() == "temporary_object")
    {
      t = sideeffect2t::allockind::temporary_object;
      if (expr.operands().size() == 1)
        migrate_expr(expr.op0(), operand);
      else if (expr.initializer().is_not_nil())
      {
        expr2tc init;
        migrate_expr(static_cast<const exprt &>(expr.initializer()), init);
        args.push_back(init);
      }
    }
    else if (expr.statement() == "cpp-throw")
    {
      // Python/C++ throw expression: side_effect_exprt("cpp-throw").
      // Maps to code_cpp_throw2tc (same IREP2 kind as the code-level throw),
      // since both ultimately call convert_throw with identical data.
      const irept::subt &exceptions_thrown =
        expr.find("exception_list").get_sub();
      std::vector<irep_idt> expr_list;
      for (const auto &e_it : exceptions_thrown)
        expr_list.push_back(e_it.id());
      expr2tc cpp_throw_operand;
      if (expr.operands().size() == 1)
        migrate_expr(expr.op0(), cpp_throw_operand);
      new_expr_ref =
        code_cpp_throw2tc(cpp_throw_operand, expr_list, expr.location());
      return;
    }
    else
    {
      log_error("Unexpected side-effect statement: {}", expr.statement());
      throw std::string("Unexpected side-effect statement: ") +
        id2string(expr.statement());
    }

    new_expr_ref = sideeffect2tc(
      plaintype,
      operand,
      thesize,
      args,
      cmt_type,
      t,
      expr.location(),
      expr.get_bool("constructor"));
    return;
  }

  if (expr.id() == irept::id_code && expr.statement() == "assign")
  {
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    new_expr_ref = code_assign2tc(op0, op1, expr.location());
    return;
  }

  if (expr.id() == irept::id_code && expr.statement() == "decl")
  {
    assert(expr.op0().id() == "symbol");
    type2tc thetype = migrate_type(expr.op0().type());
    irep_idt sym_name = expr.op0().identifier();
    if (expr.operands().size() == 1)
    {
      new_expr_ref =
        code_decl2tc(thetype, sym_name, expr2tc(), expr.location());
      return;
    }
    // 2-operand form: declaration with initializer. Preserve as code_decl2tc
    // with the init field so that migrate_expr_back can reconstruct the 2-op
    // codet and goto_convert places DEAD at the right scope boundary.
    expr2tc rhs;
    migrate_expr(expr.op1(), rhs);
    new_expr_ref = code_decl2tc(thetype, sym_name, rhs, expr.location());
    return;
  }

  if (expr.id() == irept::id_code && expr.statement() == "dead")
  {
    assert(expr.op0().id() == "symbol");
    irep_idt sym_name;
    type2tc thetype = migrate_type(expr.op0().type());
    sym_name = expr.op0().identifier();
    new_expr_ref = code_dead2tc(thetype, sym_name, expr.location());
    return;
  }

  if (expr.id() == irept::id_code && expr.statement() == "printf")
  {
    std::vector<expr2tc> ops;
    for (auto const &it : expr.operands())
    {
      expr2tc tmp_op;
      migrate_expr(it, tmp_op);
      ops.push_back(tmp_op);
    }

    if (expr.base_name().empty())
      assert(!"No base_name for code_printf2t");
    new_expr_ref = code_printf2tc(
      ops, printf_kind_from_name(expr.base_name()), expr.location());
    return;
  }

  if (expr.id() == irept::id_code && expr.statement() == "expression")
  {
    assert(expr.operands().size() == 1);
    expr2tc theop;
    migrate_expr(expr.op0(), theop);
    new_expr_ref = code_expression2tc(theop, expr.location());
    return;
  }

  if (expr.id() == irept::id_code && expr.statement() == "return")
  {
    expr2tc theop;
    if (expr.operands().size() == 1)
      migrate_expr(expr.op0(), theop);
    else
      assert(expr.operands().empty());
    new_expr_ref = code_return2tc(theop, expr.location());
    return;
  }

  if (expr.id() == irept::id_code && expr.statement() == "free")
  {
    assert(expr.operands().size() == 1);
    expr2tc theop;
    migrate_expr(expr.op0(), theop);
    new_expr_ref = code_free2tc(theop, expr.location());
    return;
  }

  if (expr.id() == irept::id_code && expr.statement() == "cpp_delete[]")
  {
    assert(expr.operands().size() == 1);
    expr2tc theop;
    migrate_expr(expr.op0(), theop);
    new_expr_ref = code_cpp_del_array2tc(theop, expr.location());
    return;
  }

  if (expr.id() == irept::id_code && expr.statement() == "cpp_delete")
  {
    assert(expr.operands().size() == 1);
    expr2tc theop;
    migrate_expr(expr.op0(), theop);
    new_expr_ref = code_cpp_delete2tc(theop, expr.location());
    return;
  }

  if (expr.id() == "object_descriptor")
  {
    type = migrate_type(expr.op0().type());
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    new_expr_ref = object_descriptor2tc(type, op0, op1, 0);
    return;
  }

  if (expr.id() == irept::id_code && expr.statement() == "function_call")
  {
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);

    std::vector<expr2tc> args;
    const exprt &irep_args = expr.op2();
    assert(irep_args.is_not_nil());
    forall_operands (it, irep_args)
    {
      expr2tc tmp;
      migrate_expr(*it, tmp);
      args.push_back(tmp);
    }

    new_expr_ref = code_function_call2tc(op0, op1, args, expr.location());
    return;
  }

  if (expr.id() == "invalid-pointer")
  {
    expr2tc op0;
    migrate_expr(expr.op0(), op0);
    new_expr_ref = invalid_pointer2tc(op0);
    return;
  }

  if (expr.id() == "code" && expr.statement() == "skip")
  {
    new_expr_ref = code_skip2tc(get_empty_type(), expr.location());
    return;
  }

  if (expr.id() == "code" && expr.statement() == "goto")
  {
    new_expr_ref = code_goto2tc(expr.get("destination"), expr.location());
    return;
  }

  if (expr.id() == "comma")
  {
    type = migrate_type(expr.type());
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    new_expr_ref = code_comma2tc(type, op0, op1);
    return;
  }

  if (expr.id() == "code" && expr.statement() == "asm")
  {
    type = migrate_type(expr.type());
    const irep_idt &str = expr.op0().value();
    new_expr_ref = code_asm2tc(type, str, expr.location());
    return;
  }

  if (expr.id() == "code" && expr.statement() == "cpp-throw")
  {
    // No type,
    const irept::subt &exceptions_thrown =
      expr.find("exception_list").get_sub();

    std::vector<irep_idt> expr_list;
    for (const auto &e_it : exceptions_thrown)
    {
      expr_list.push_back(e_it.id());
    }

    expr2tc operand;
    if (expr.operands().size() == 1)
    {
      migrate_expr(expr.op0(), operand);
    }
    else
    {
      operand = expr2tc();
    }

    new_expr_ref = code_cpp_throw2tc(operand, expr_list, expr.location());
    return;
  }

  // V1 of the symbol-table V-track (esbmc/esbmc#4715). Four kinds had only
  // a back-arm (or neither direction) and could not round-trip through the
  // migration layer. Adding the forward arms here -- with the matching back
  // arms in migrate_expr_back -- makes IREP2 -> legacy -> IREP2 idempotent on
  // each, the gate the V-track plan named for the value-side flip (V2). These
  // arms are dead code in the pipeline today; nothing constructs the matching
  // legacy form until V2 routes symbol bodies through the migration layer.
  if (expr.id() == "code" && expr.statement() == "block")
  {
    std::vector<expr2tc> ops;
    ops.reserve(expr.operands().size());
    for (const auto &op : expr.operands())
    {
      // Flatten decl-block children into this block so the back-migrated
      // code_block contains code_decl2tc items directly. This prevents an
      // extra code_block layer that would cause convert_block to emit DEAD
      // immediately after the initializer assignment instead of at scope end.
      if (op.id() == irept::id_code && op.statement() == "decl-block")
      {
        for (const auto &decl_op : op.operands())
        {
          expr2tc o;
          migrate_expr(decl_op, o);
          ops.push_back(o);
        }
      }
      else if (
        op.id() == irept::id_code && op.statement() == "label" &&
        op.op0().id() == irept::id_code &&
        op.op0().statement() == "decl-block" && op.op0().operands().size() > 1)
      {
        // `lbl: int x, y;` -- the label marks the first declaration and the
        // rest follow it here, so the declarations gain no scope of their own
        // (see the label arm below).
        const exprt &decls = op.op0();
        expr2tc first;
        migrate_expr(decls.op0(), first);
        ops.push_back(code_label2tc(op.get("label"), first, op.location()));
        for (std::size_t i = 1; i < decls.operands().size(); ++i)
        {
          expr2tc o;
          migrate_expr(decls.operands()[i], o);
          ops.push_back(o);
        }
      }
      else
      {
        expr2tc o;
        migrate_expr(op, o);
        ops.push_back(o);
      }
    }
    new_expr_ref = code_block2tc(
      ops,
      expr.location(),
      static_cast<const locationt &>(expr.end_location()));
    return;
  }

  // V.4 structured control-flow code kinds (esbmc/esbmc#4715). Forward arms
  // for the legacy structured codet statements; nil sub-operands (an absent
  // else / for-init / for-cond / for-iter) migrate to a null expr2tc and back,
  // so the round-trip is exact. V.4.1: the legacy node's source location is
  // carried into the (non-reflected) code_*2t::location field and restored on
  // the way back, so a future IREP2-native goto_convert can stamp instructions.
  if (expr.id() == "code" && expr.statement() == "ifthenelse")
  {
    expr2tc cond;
    expr2tc then_case;
    expr2tc else_case;
    migrate_expr(expr.op0(), cond);
    migrate_expr(expr.op1(), then_case);
    // The Clang C frontend only adds an else operand when an else branch
    // exists; op2() on a 2-operand node is UB. Check via the count.
    if (expr.operands().size() >= 3 && expr.operands()[2].is_not_nil())
      migrate_expr(expr.op2(), else_case);
    new_expr_ref =
      code_ifthenelse2tc(cond, then_case, else_case, expr.location());
    return;
  }

  if (expr.id() == "code" && expr.statement() == "while")
  {
    expr2tc cond;
    expr2tc body;
    migrate_expr(expr.op0(), cond);
    migrate_expr(expr.op1(), body);
    new_expr_ref =
      code_while2tc(cond, body, expr.location(), get_pragma_unroll(expr));
    return;
  }

  if (expr.id() == "code" && expr.statement() == "dowhile")
  {
    expr2tc cond;
    expr2tc body;
    migrate_expr(expr.op0(), cond);
    migrate_expr(expr.op1(), body);
    new_expr_ref =
      code_dowhile2tc(cond, body, expr.location(), get_pragma_unroll(expr));
    return;
  }

  if (expr.id() == "code" && expr.statement() == "assert")
  {
    expr2tc guard;
    migrate_expr(expr.op0(), guard);
    new_expr_ref = code_assert2tc(guard, expr.location());
    return;
  }

  if (expr.id() == "code" && expr.statement() == "assume")
  {
    expr2tc guard;
    migrate_expr(expr.op0(), guard);
    new_expr_ref = code_assume2tc(guard, expr.location());
    return;
  }

  if (expr.id() == "code" && expr.statement() == "for")
  {
    expr2tc init;
    expr2tc cond;
    expr2tc iter;
    expr2tc body;
    migrate_expr(expr.op0(), init);
    migrate_expr(expr.op1(), cond);
    migrate_expr(expr.op2(), iter);
    migrate_expr(expr.op3(), body);
    new_expr_ref = code_for2tc(
      init, cond, iter, body, expr.location(), get_pragma_unroll(expr));
    return;
  }

  if (expr.id() == "code" && expr.statement() == "switch")
  {
    expr2tc value;
    expr2tc body;
    migrate_expr(expr.op0(), value);
    migrate_expr(expr.op1(), body);
    new_expr_ref = code_switch2tc(value, body, expr.location());
    return;
  }

  if (expr.id() == "code" && expr.statement() == "break")
  {
    new_expr_ref = code_break2tc(expr.location());
    return;
  }

  if (expr.id() == "code" && expr.statement() == "continue")
  {
    new_expr_ref = code_continue2tc(expr.location());
    return;
  }

  if (expr.id() == "code" && expr.statement() == "label")
  {
    // A label whose body is a single-declaration decl-block (e.g. the C++ OM's
    // `__ESBMC_HIDE: char *s = ...;`) must not gain a scope boundary on the
    // round-trip. code("decl-block") forward-migrates to code_block2t, which
    // back-migrates to code("block"); convert_block then unwinds the decl's
    // destructor at the block end -- a premature DEAD that kills the variable
    // before its later uses (esbmc/esbmc#4715). convert_decl_block introduces
    // no such scope, so flatten the single-decl labeled decl-block to the bare
    // decl: it round-trips as label(decl) and convert_decl defers the DEAD to
    // the enclosing scope, matching the legacy path. A label labels exactly one
    // statement, so the only multi-decl shape is `lbl: int x, y;`, which the
    // block arm above splits into label(x) followed by y.
    const exprt &body = expr.op0();
    const exprt &labelled =
      (body.id() == "code" && body.statement() == "decl-block" &&
       body.operands().size() == 1)
        ? body.op0()
        : body;
    expr2tc code;
    migrate_expr(labelled, code);
    new_expr_ref = code_label2tc(expr.get("label"), code, expr.location());
    return;
  }

  // decl-block: a compound-declaration block (e.g. "int x, y;" in C99
  // for-init). When the enclosing code("block") is migrated, decl-block
  // children are flattened inline (see the block arm above). This arm handles
  // decl-block appearing outside a block context (e.g. as a for-init); migrate
  // each decl and wrap in a code_block2t that back-migrates as code("block").
  // goto_convert treats "block" and "decl-block" identically for for-init, so
  // the extra scope boundary is harmless there.
  if (expr.id() == "code" && expr.statement() == "decl-block")
  {
    std::vector<expr2tc> ops;
    for (const auto &op : expr.operands())
    {
      expr2tc o;
      migrate_expr(op, o);
      ops.push_back(o);
    }
    new_expr_ref = code_block2tc(ops, expr.location());
    return;
  }

  // switch_case: one case/default arm inside a switch body.
  if (expr.id() == "code" && expr.statement() == "switch_case")
  {
    const auto &sc = to_code_switch_case(to_code(expr));
    expr2tc case_op;
    expr2tc case_op_hi;
    expr2tc body;
    if (!sc.is_default())
      migrate_expr(sc.case_op(), case_op);
    migrate_expr(sc.case_range_hi(), case_op_hi);
    migrate_expr(sc.code(), body);
    new_expr_ref = code_switch_case2tc(
      sc.is_default(), case_op, body, expr.location(), case_op_hi);
    return;
  }

  if (expr.id() == "code" && expr.statement() == "cpp-catch")
  {
    // A cpp-catch node is one of two things:
    //  - the source-level try/catch statement, whose operands[0] is the try
    //    block and operands[1..N] the catch-handler blocks (each carrying its
    //    catchable-type id in the "exception_id" attribute set by
    //    adjust_catch);
    //  - the post-goto-convert CATCH-push/pop marker, built directly by
    //    convert_catch with only a catchable-type list and no operands.
    // Carry the operands and per-handler ids so the source form survives the
    // --irep2-bodies round-trip; convert_catch reads them back. The marker form
    // simply has no operands. The legacy top-level "exception_list" attribute
    // belongs to the throw-decl family and is not set on a catch, so the id
    // list is derived from the per-handler "exception_id" attributes.
    std::vector<irep_idt> expr_list;
    std::vector<expr2tc> ops;
    const codet::operandst &operands = expr.operands();
    if (operands.empty())
    {
      // Marker form: the catchable-type list rides the top-level attribute.
      const irept::subt &exceptions = expr.find("exception_list").get_sub();
      for (const auto &e_it : exceptions)
        expr_list.push_back(e_it.id());
    }
    else
    {
      // Source form: operands[0] is the try block, operands[1..N] the handler
      // blocks, each carrying its id in the "exception_id" attribute.
      for (std::size_t i = 0; i < operands.size(); i++)
      {
        expr2tc op;
        migrate_expr(operands[i], op);
        ops.push_back(op);
        if (i != 0)
          expr_list.push_back(operands[i].get("exception_id"));
      }
    }
    new_expr_ref = code_cpp_catch2tc(expr_list, ops, expr.location());
    return;
  }

  if (expr.id() == "pointer_capability")
  {
    expr2tc theval;
    migrate_expr(expr.op0(), theval);
    type2tc type = migrate_type(expr.type());
    new_expr_ref = pointer_capability2tc(type, theval);
    return;
  }

  if (expr.id() == "isinf")
  {
    expr2tc theval;
    migrate_expr(expr.op0(), theval);

    new_expr_ref = isinf2tc(theval);
    return;
  }

  if (expr.id() == "isnormal")
  {
    expr2tc theval;
    migrate_expr(expr.op0(), theval);

    new_expr_ref = isnormal2tc(theval);
    return;
  }

  if (expr.id() == "isfinite")
  {
    expr2tc theval;
    migrate_expr(expr.op0(), theval);

    new_expr_ref = isfinite2tc(theval);
    return;
  }

  if (expr.id() == "signbit")
  {
    expr2tc theval;
    migrate_expr(expr.op0(), theval);

    new_expr_ref = signbit2tc(theval);
    return;
  }

  if (expr.id() == "popcount")
  {
    expr2tc theval;
    migrate_expr(expr.op0(), theval);

    // popcount2t is always int; a CBMC binary types the count itself (Kani
    // emits u32), so keep that type for whatever the count is assigned to.
    new_expr_ref =
      coerce_to_type(popcount2tc(theval), migrate_type(expr.type()));
    return;
  }

  if (expr.id() == "bswap")
  {
    expr2tc theval;
    migrate_expr(expr.op0(), theval);
    type = migrate_type(expr.type());

    new_expr_ref = bswap2tc(type, theval);
    return;
  }

  if (expr.id() == "concat")
  {
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    type = migrate_type(expr.type());
    new_expr_ref = concat2tc(type, op0, op1);
    return;
  }

  if (expr.id() == "extract")
  {
    type = migrate_type(expr.type());

    expr2tc theop;
    migrate_expr(expr.op0(), theop);
    unsigned int upper = atoi(expr.get("upper").as_string().c_str());
    unsigned int lower = atoi(expr.get("lower").as_string().c_str());
    new_expr_ref = extract2tc(type, theop, upper, lower);
    return;
  }

  if (expr.id() == "array_lambda")
  {
    type = migrate_type(expr.type());
    expr2tc args[2];
    migrate_expr(expr.op0(), args[0]);
    migrate_expr(expr.op1(), args[1]);
    new_expr_ref = array_lambda2tc(type, args[0], args[1]);
    return;
  }

  if (expr.id() == "forall")
  {
    type = migrate_type(expr.type());
    expr2tc args[2];
    migrate_expr(expr.op0(), args[0]);
    migrate_expr(expr.op1(), args[1]);
    new_expr_ref = forall2tc(type, args[0], args[1]);
    return;
  }

  if (expr.id() == "exists")
  {
    type = migrate_type(expr.type());
    expr2tc args[2];
    migrate_expr(expr.op0(), args[0]);
    migrate_expr(expr.op1(), args[1]);
    new_expr_ref = exists2tc(type, args[0], args[1]);
    return;
  }

  // TRANSCODER START
  if (expr.id() == "object_size")
  {
    assert(expr.operands().size() == 1);
    type = migrate_type(expr.type());

    // __CPROVER_OBJECT_SIZE counts *bytes*, which is what
    // __ESBMC_builtin_object_size's type-0 mode reports for heap, stack and
    // static objects alike; __ESBMC_get_object_size returns the addressed
    // array's element count, so it agreed only for char.
    const std::string function = "c:@F@__ESBMC_builtin_object_size";
    constant_exprt kind(expr.type());
    kind.set_value(integer2binary(
      esbmc_object_size_whole, atoi(expr.type().width().as_string().c_str())));
    const std::vector<exprt> args = {expr.op0(), kind};

    // The result is a *call*: object_size resolves its object by dereference,
    // which is symex machinery, so there is nothing to evaluate in place. CBMC
    // serialises it inside an expression, so it is spelled as an
    // expression-context call and lift_call_expressions() hoists it out to
    // statement level once the binary is loaded.
    new_expr_ref = invoke_intrinsic(function, expr.type(), args);
    return;
  }

  if (expr.id() == "overflow_result-+")
  {
    // Overflow_result : {result = op0 + op1, overflowed = overflow(op0 + op1)}
    type = migrate_type(expr.type());
    assert(expr.operands().size() == 2);
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    expr2tc add = add2tc(op0->type, op0, op1); // XXX type?

    std::vector<expr2tc> members;
    members.push_back(add2tc(op0->type, op0, op1));
    members.push_back(overflow2tc(add2tc(op0->type, op0, op1)));
    new_expr_ref = constant_struct2tc(type, members);
    return;
  }

  if (expr.id() == "overflow_result--")
  {
    // Overflow_result : {result = op0 - op1, overflowed = overflow(op0 - op1)}
    type = migrate_type(expr.type());
    assert(expr.operands().size() == 2);
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    expr2tc add = sub2tc(op0->type, op0, op1); // XXX type?

    std::vector<expr2tc> members;
    members.push_back(sub2tc(op0->type, op0, op1));
    members.push_back(overflow2tc(sub2tc(op0->type, op0, op1)));
    new_expr_ref = constant_struct2tc(type, members);
    return;
  }

  if (expr.id() == "overflow_result-shr")
  {
    // Overflow_result : {result = op0 >> op1, overflowed = overflow(op0 >>
    // op1)}
    type = migrate_type(expr.type());
    assert(expr.operands().size() == 2);
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    expr2tc add = ashr2tc(op0->type, op0, op1); // XXX type?

    std::vector<expr2tc> members;
    members.push_back(ashr2tc(op0->type, op0, op1));
    members.push_back(overflow2tc(ashr2tc(op0->type, op0, op1)));
    new_expr_ref = constant_struct2tc(type, members);
    return;
  }

  if (expr.id() == "overflow_result-*")
  {
    // Overflow_result : {result = op0 * op1, overflowed = overflow(op0 * op1)}
    type = migrate_type(expr.type());
    assert(expr.operands().size() == 2);
    expr2tc op0;
    expr2tc op1;
    convert_operand_pair(expr, op0, op1);
    expr2tc add = mul2tc(op0->type, op0, op1); // XXX type?

    std::vector<expr2tc> members;
    members.push_back(mul2tc(op0->type, op0, op1));
    members.push_back(overflow2tc(mul2tc(op0->type, op0, op1)));
    new_expr_ref = constant_struct2tc(type, members);
    return;
  }

  if (expr.id() == "r_ok" || expr.id() == "w_ok" || expr.id() == "rw_ok")
  {
    new_expr_ref = migrate_pointer_ok(expr);
    return;
  }

  if (expr.id() == "new_object")
  {
    // C++ constructor "this" placeholder: typed, no operands. Appears inside
    // temporary_object initializers; replaced by replace_new_object before
    // goto_convert processes the body.
    new_expr_ref = new_object2tc(migrate_type(expr.type()));
    return;
  }
  // TRANSCODER END

  // Thrown rather than abort()ed, matching migrate_type0 below: an id this
  // does not know is reachable from *external* input -- a corrupted or
  // truncated goto-binary carries whatever byte sequence it likes -- and
  // create_goto_program's handler turns a throw into a graceful error exit
  // (roadmap 4.7), where an abort is indistinguishable from an ESBMC crash.
  log_error("{}\nmigrate expr failed", expr);
  throw std::string("migrate expr failed: ") + id2string(expr.id());
}

/// Legacy forms of migrated aggregate types, keyed on node identity.
///
/// Identity keying is sound because the entry pins the `type2tc`, so the node
/// cannot be freed and its address reused, and `irep_container` is
/// copy-on-write: a node the cache references detaches on write rather than
/// mutating in place. migrate_type_back() reads no globals, so the legacy form
/// is a pure function of the node -- unlike the forward direction, which reads
/// `config` and `migrate_namespace_lookup`, so this key scheme must not be
/// copied to it. The pinned `type2tc` keeps the key valid; the `typet` is the
/// memoised result.
using back_cachet =
  std::unordered_map<const type2t *, std::pair<type2tc, typet>>;

static thread_local back_cachet back_cache;
static constexpr size_t back_cache_capacity = 4096;

void migrate_type_back_cache_clear()
{
  back_cache.clear();
}

static void migrate_struct_bases_back(const struct_type2t &ref, typet &type)
{
  if (!ref.has_bases)
    return;
  irept::subt &bases = type.add("bases").get_sub();
  for (const irep_idt &b : ref.bases)
    bases.emplace_back(b);
}

static void
migrate_ctor_dtor_marker_back(const code_type2t &ref, code_typet &code)
{
  if (ref.return_marker.empty())
    return;
  code.return_type() = typet(ref.return_marker);
  if (ref.implicit_union_copy_move)
    code.return_type().set("#implicit_union_copy_move_constructor", true);
}

static void
migrate_exception_spec_back(const code_type2t &ref, code_typet &code)
{
  if (ref.exception_kind.empty())
    return;
  code.set(exception_specificationt::kind_attribute(), ref.exception_kind);
  if (ref.exception_kind != "dynamic")
    return;
  // An unresolved throw() comes back resolved, which means the same.
  if (!ref.exception_decl.empty())
  {
    irept &decl = code.add("exception_spec_decl");
    for (const type2tc &t : ref.exception_decl)
      decl.get_sub().push_back(migrate_type_back(t));
    return;
  }
  irept types;
  for (const irep_idt &id : ref.exception_types)
    types.get_sub().emplace_back(id);
  code.set(exception_specificationt::types_attribute(), types);
}

static typet migrate_type_back_uncached(const type2tc &ref);

typet migrate_type_back(const type2tc &ref)
{
  if (ref->type_id != type2t::struct_id && ref->type_id != type2t::union_id)
    return migrate_type_back_uncached(ref);

  auto it = back_cache.find(ref.get());
  if (it != back_cache.end())
    return it->second.second;

  typet result = migrate_type_back_uncached(ref);
  // goto_convert clears per function, but symex calls this too and has no such
  // boundary, so bound the cache rather than let it grow for the life of the
  // process as the pool removed in daa066ad91a4 did. Evicting only loses
  // sharing, never correctness.
  if (back_cache.size() >= back_cache_capacity)
    back_cache.clear();
  back_cache.emplace(ref.get(), std::make_pair(ref, result));
  return result;
}

/// `#constant` and `#cpp_type` are comment fields: writing them when unset
/// still inserts the key, which the printer then reads back as a qualifier or a
/// spelling (§158).
static void restore_type_comments(
  typet &t,
  bool constant_qualified,
  const irep_idt &cpp_type)
{
  if (constant_qualified)
    t.cmt_constant(true);
  if (!cpp_type.empty())
    t.cpp_type(cpp_type);
}

/// The layout attributes that struct_type2t and union_type2t both carry.
template <class record_type2t>
static void migrate_layout_attributes_back(const record_type2t &ref, typet &t)
{
  if (ref.packed)
    t.set("packed", true);
  if (ref.alignment != 0)
    t.set("alignment", constant_exprt(ref.alignment, size_type()));
  if (ref.max_field_alignment != 0)
    t.set("max_field_alignment", ref.max_field_alignment);
}

static typet migrate_type_back_uncached(const type2tc &ref)
{
  switch (ref->type_id)
  {
  case type2t::bool_id:
    return bool_typet();
  case type2t::empty_id:
    return empty_typet();
  case type2t::symbol_id:
  {
    const symbol_type2t &ref2 = to_symbol_type(ref);
    return symbol_typet(ref2.symbol_name);
  }
  case type2t::struct_id:
  {
    const struct_type2t &ref2 = to_struct_type(ref);
    struct_typet thetype;

    thetype.components() = migrate_components_back(
      ref2.members,
      ref2.member_names,
      ref2.member_pretty_names,
      ref2.member_base_names);
    thetype.set("tag", ref2.name);
    migrate_layout_attributes_back(ref2, thetype);
    if (!ref2.python_aggregate.empty())
      set_python_aggregate_kind(thetype, ref2.python_aggregate);
    migrate_struct_bases_back(ref2, thetype);
    return thetype;
  }
  case type2t::union_id:
  {
    const union_type2t &ref2 = to_union_type(ref);
    union_typet thetype;

    thetype.components() = migrate_components_back(
      ref2.members, ref2.member_names, ref2.member_pretty_names, {});
    thetype.set("tag", ref2.name);
    migrate_layout_attributes_back(ref2, thetype);
    return thetype;
  }
  case type2t::code_id:
  {
    const code_type2t &ref2 = to_code_type(ref);
    code_typet code;
    typet ret_type = migrate_type_back(ref2.ret_type);

    assert(ref2.arguments.size() == ref2.argument_names.size());

    code.arguments() = migrate_arguments_back(ref2);
    code.return_type() = std::move(ret_type);

    migrate_exception_spec_back(ref2, code);
    migrate_ctor_dtor_marker_back(ref2, code);

    if (ref2.ellipsis)
      code.make_ellipsis();
    if (ref2.prototyped)
      code.set("#prototyped", true);

    return code;
  }
  case type2t::array_id:
  {
    const array_type2t &ref2 = to_array_type(ref);

    array_typet thetype;
    thetype.subtype() = migrate_type_back(ref2.subtype);
    if (ref2.size_is_infinite)
    {
      thetype.set("size", "infinity");
    }
    else
    {
      thetype.size() = migrate_expr_back(ref2.array_size);
    }

    return thetype;
  }
  case type2t::vector_id:
  {
    const vector_type2t &ref2 = to_vector_type(ref);

    vector_typet thetype;
    thetype.subtype() = migrate_type_back(ref2.subtype);
    assert(!ref2.size_is_infinite);
    thetype.size() = migrate_expr_back(ref2.array_size);

    return thetype;
  }
  case type2t::pointer_id:
  {
    const pointer_type2t &ref2 = to_pointer_type(ref);

    typet subtype = migrate_type_back(ref2.subtype);
    pointer_typet thetype(subtype);
    if (ref2.carry_provenance)
      thetype.can_carry_provenance(true);
    if (ref2.ref_kind == pointer_ref_kindt::RVALUE)
      thetype.set("#rvalue_reference", true);
    else if (ref2.ref_kind == pointer_ref_kindt::LVALUE)
      thetype.set("#reference", true);
    return thetype;
  }
  case type2t::unsignedbv_id:
  {
    const unsignedbv_type2t &ref2 = to_unsignedbv_type(ref);

    unsignedbv_typet t(ref2.width);
    restore_type_comments(t, ref2.constant_qualified, ref2.cpp_type);
    return t;
  }
  case type2t::signedbv_id:
  {
    const signedbv_type2t &ref2 = to_signedbv_type(ref);

    signedbv_typet t(ref2.width);
    restore_type_comments(t, ref2.constant_qualified, ref2.cpp_type);
    return t;
  }
  case type2t::fixedbv_id:
  {
    const fixedbv_type2t &ref2 = to_fixedbv_type(ref);

    fixedbv_typet thetype;
    thetype.set_integer_bits(ref2.integer_bits);
    thetype.set_width(ref2.width);
    return thetype;
  }
  case type2t::floatbv_id:
  {
    const floatbv_type2t &ref2 = to_floatbv_type(ref);

    floatbv_typet thetype;
    thetype.set_f(ref2.fraction);
    thetype.set_width(ref2.get_width());
    restore_type_comments(thetype, false, ref2.cpp_type);
    return thetype;
  }
  case type2t::complex_id:
  {
    // complex_typet::set_base_type populates the (real, imag) components
    // for us from the element type.
    complex_typet thetype;
    thetype.set_base_type(migrate_type_back(to_complex_type(ref).subtype));
    return thetype;
  }
  case type2t::cpp_name_id:
  {
    const cpp_name_type2t &ref2 = to_cpp_name_type(ref);
    exprt thetype("cpp-name");
    exprt name("name");
    name.identifier(ref2.name);
    thetype.get_sub().push_back(name);

    if (!ref2.template_args.empty())
    {
      exprt args("template_args");
      exprt &arglist = static_cast<exprt &>(args.add("arguments"));
      for (auto const &it : ref2.template_args)
      {
        typet tmp = migrate_type_back(it);
        exprt type("type");
        type.type() = tmp;
        arglist.copy_to_operands(type); // Yep, that's how it's structured.
      }

      thetype.get_sub().push_back(args);
    }

    typet ret;
    ret.swap(thetype);
    return ret;
  }
  default:

    log_error("Unrecognized type in migrate_type_back");
    abort();
  }
}

// Only set the flag when it is on: `set` stores an explicit "0" rather than
// omitting the attribute, which would change the irep the round-trip produces.
static void set_implicit_flag(exprt &e, bool implicit)
{
  if (implicit)
    e.implicit(true);
}

namespace
{
/** Legacy form of every node already visited, keyed by its address.
 *
 *  A propagated `with` chain over a nested array is a DAG -- each store
 *  references the chain both as the store's source and inside the `index` of
 *  the row it updates -- so an unmemoised expansion into the legacy tree
 *  visits a number of paths exponential in the store count (R52 in
 *  docs/roadmap/goto-symex-verification-plan.md).
 *
 *  Nothing is pinned, so no node's refcount moves and the copy-on-write
 *  in-place rewrites elsewhere in the engine are unaffected. Keying on the
 *  address is sound only while the outermost caller's `expr2tc` holds every
 *  node the walk reaches, so the map is dropped when that call returns.
 *
 *  renaming.cpp's sibling memo threads its cache as a parameter, which gets
 *  that scoping from the language rather than from a counter. It is not an
 *  option here: the dispatch recurses through 196 call sites and the
 *  signature is public at 308 more. */
thread_local std::unordered_map<const expr2t *, exprt> expr_back_cache;
thread_local unsigned expr_back_depth = 0;

struct expr_back_scopet
{
  expr_back_scopet()
  {
    ++expr_back_depth;
  }
  ~expr_back_scopet()
  {
    if (--expr_back_depth == 0)
      expr_back_cache.clear();
  }
};
} // namespace

/* migrate_expr_back's sideeffect arm, split out so the dispatch stays under
 * the complexity gate: the arm is a hand-rolled kind chain, which modified CCN
 * cannot collapse the way it collapses a switch. */
static const char *back_sideeffect_statement(sideeffect2t::allockind kind)
{
  switch (kind)
  {
  case sideeffect2t::allockind::malloc:
    return "malloc";
  case sideeffect2t::allockind::realloc:
    return "realloc";
  case sideeffect2t::allockind::alloca:
    return "alloca";
  case sideeffect2t::allockind::cpp_new:
    return "cpp_new";
  case sideeffect2t::allockind::cpp_new_arr:
    return "cpp_new[]";
  case sideeffect2t::allockind::nondet:
    return "nondet";
  case sideeffect2t::allockind::va_arg:
    return "va_arg";
  case sideeffect2t::allockind::function_call:
    return "function_call";
  case sideeffect2t::allockind::preincrement:
    return "preincrement";
  case sideeffect2t::allockind::postincrement:
    return "postincrement";
  case sideeffect2t::allockind::predecrement:
    return "predecrement";
  case sideeffect2t::allockind::postdecrement:
    return "postdecrement";
  case sideeffect2t::allockind::old_snapshot:
    return "old_snapshot";
  case sideeffect2t::allockind::assigns_target:
    return "assigns_target";
  case sideeffect2t::allockind::statement_expression:
    return "statement_expression";
  case sideeffect2t::allockind::temporary_object:
    return "temporary_object";
  case sideeffect2t::allockind::gcc_conditional_expression:
    return "gcc_conditional_expression";
  case sideeffect2t::allockind::cpp_delete:
    return "cpp_delete";
  case sideeffect2t::allockind::cpp_delete_array:
    return "cpp_delete[]";
  default:

    log_error("Unexpected side effect type when back-converting");
    abort();
  }
}

static void back_sideeffect_cpp_delete(const sideeffect2t &ref2, exprt &theexpr)
{
  // op0 = pointer (in `operand`); arguments[0] = destructor call, if any,
  // arguments[1] = replaced operator delete, if any, arguments[2] = its
  // alignment, if aligned. remove_cpp_delete asserts exactly one operand and
  // reads the named subs back out.
  theexpr.copy_to_operands(migrate_expr_back(ref2.operand));
  if (!ref2.arguments.empty() && !is_nil_expr(ref2.arguments[0]))
    theexpr.set("destructor", migrate_expr_back(ref2.arguments[0]));
  if (ref2.arguments.size() > 1 && !is_nil_expr(ref2.arguments[1]))
    theexpr.add("dealloc_function") = migrate_expr_back(ref2.arguments[1]);
  if (ref2.arguments.size() > 2)
    theexpr.add("dealloc_alignment") = migrate_expr_back(ref2.arguments[2]);
}

static void back_sideeffect_cpp_new(const sideeffect2t &ref2, exprt &theexpr)
{
  // cpp_new has no operands in source form (size lives in the size field,
  // handled below; the initializer, if any, is carried in arguments[0], a
  // replaced operator new in arguments[1], the value-initialisation marker in
  // arguments[2], the braced list's filler in arguments[3], an array
  // placement new's address in arguments[4], and a user-placement operator
  // new's placement arguments from arguments[5]).
  if (!ref2.arguments.empty() && !is_nil_expr(ref2.arguments[0]))
    theexpr.initializer(migrate_expr_back(ref2.arguments[0]));
  if (ref2.arguments.size() > 1 && !is_nil_expr(ref2.arguments[1]))
    theexpr.add("alloc_function") = migrate_expr_back(ref2.arguments[1]);
  if (ref2.arguments.size() > 2 && !is_nil_expr(ref2.arguments[2]))
    theexpr.set("zero_initialized", true);
  if (ref2.arguments.size() > 3)
    theexpr.add("array_filler") = migrate_expr_back(ref2.arguments[3]);
  if (ref2.arguments.size() > 4)
    theexpr.add("placement") = migrate_expr_back(ref2.arguments[4]);
  if (ref2.arguments.size() > 5)
  {
    exprt alloc_args("arguments");
    for (std::size_t i = 5; i < ref2.arguments.size(); ++i)
      alloc_args.copy_to_operands(migrate_expr_back(ref2.arguments[i]));
    theexpr.add("alloc_arguments") = alloc_args;
  }
}

static void back_sideeffect_operands(const sideeffect2t &ref2, exprt &theexpr)
{
  switch (ref2.kind)
  {
  case sideeffect2t::allockind::function_call:
  {
    // "Operand" is 1st op,
    exprt operand = migrate_expr_back(ref2.operand);
    // 2nd op is "arguments".
    exprt args("arguments");
    for (const auto &argument : ref2.arguments)
      args.copy_to_operands(migrate_expr_back(argument));
    theexpr.copy_to_operands(operand, args);
    break;
  }
  case sideeffect2t::allockind::nondet:
    break;
  case sideeffect2t::allockind::temporary_object:
    // initializer-form (operands empty, initializer carries body) vs
    // 1-op form (single direct operand). Back-migration preserves the
    // invariant: arguments[0] → theexpr.initializer(), operand →
    // copy_to_operands().
    if (!ref2.arguments.empty())
      theexpr.initializer(migrate_expr_back(ref2.arguments[0]));
    else if (!is_nil_expr(ref2.operand))
      theexpr.copy_to_operands(migrate_expr_back(ref2.operand));
    break;
  case sideeffect2t::allockind::gcc_conditional_expression:
    // op0 = condition (in `operand`), op1 = false-branch (in arguments[0]).
    theexpr.copy_to_operands(migrate_expr_back(ref2.operand));
    if (!ref2.arguments.empty())
      theexpr.copy_to_operands(migrate_expr_back(ref2.arguments[0]));
    break;
  case sideeffect2t::allockind::cpp_delete:
  case sideeffect2t::allockind::cpp_delete_array:
    back_sideeffect_cpp_delete(ref2, theexpr);
    break;
  case sideeffect2t::allockind::cpp_new:
  case sideeffect2t::allockind::cpp_new_arr:
    back_sideeffect_cpp_new(ref2, theexpr);
    break;
  case sideeffect2t::allockind::malloc:
  case sideeffect2t::allockind::realloc:
    theexpr.copy_to_operands(migrate_expr_back(ref2.operand));
    if (!ref2.arguments.empty())
      theexpr.add("alloc_alignment") = migrate_expr_back(ref2.arguments[0]);
    break;
  default:
    theexpr.copy_to_operands(migrate_expr_back(ref2.operand));
  }
}

static exprt back_sideeffect(const expr2tc &ref)
{
  const sideeffect2t &ref2 = to_sideeffect2t(ref);
  typet thetype = migrate_type_back(ref->type);
  exprt theexpr("sideeffect", thetype);
  typet cmttype;
  // Nil, not default-constructed: an empty irep is a third state that
  // is_not_nil() reports as present, and cmt_size() below writes it
  // unconditionally. A reader then picks the empty sub over a real size and
  // migrating it aborts.
  exprt size = nil_exprt();

  if (!is_nil_type(ref2.alloctype))
    cmttype = migrate_type_back(ref2.alloctype);

  if (!is_nil_expr(ref2.size))
    size = migrate_expr_back(ref2.size);
  back_sideeffect_operands(ref2, theexpr);

  // Only when there is something to say. Writing these unconditionally gives a
  // node that never had them a `#type: empty` and a `#size: nil`, which is
  // invisible to irept::operator== -- comments are not compared -- but shows up
  // in every printed symbol table and goto program (§155). Keyed off the source
  // fields rather than off the locals: a default-constructed `typet` has an
  // empty id, and `is_not_nil()` reports that as present, which is the same
  // third state the `size` comment above warns about.
  // Nil *and* empty: `side_effect_function_call2tc` stores `get_empty_type()`
  // as the canonical alloctype because that is what round-trips (:533), but the
  // legacy node it came from carries no `#type` at all, so writing the empty
  // type back invents one (§157.1).
  if (!is_nil_type(ref2.alloctype) && !is_empty_type(ref2.alloctype))
    theexpr.cmt_type(cmttype);
  if (!is_nil_expr(ref2.size))
    theexpr.cmt_size(size);

  // For cpp_new[] also restore the "size" field the frontend uses. Under
  // --irep2-bodies this back-migration feeds the legacy conversion pipeline,
  // which reads "size" and re-mirrors it into "#size"; writing only "#size"
  // would leave "size" empty and the array size would be lost downstream.
  if (
    (ref2.kind == sideeffect2t::allockind::cpp_new ||
     ref2.kind == sideeffect2t::allockind::cpp_new_arr) &&
    size.is_not_nil())
    theexpr.size(size);
  theexpr.statement(back_sideeffect_statement(ref2.kind));

  // Read after the frontend by clang_cpp_maint::adjust_init; see sideeffect2t.
  if (ref2.constructor)
    theexpr.set("constructor", true);

  // Restored. goto_convert falls back to the enclosing statement's location for
  // a side effect carrying none, so a call's instruction took the statement's
  // column rather than its own; carrying the location back gives it the call's
  // (scope-clang-c-irep2.md §156).
  if (ref2.location.is_not_nil())
    theexpr.location() = ref2.location;
  return theexpr;
}

/// Restores `#cformat` only when there is one: it is a comment field, but an
/// empty one still makes c_expr2string prefer it over deriving the text, so it
/// would print nothing at all (§63).
static exprt with_cformat(exprt e, const irep_idt &cformat)
{
  if (!cformat.empty())
    e.cformat(cformat);
  return e;
}

static exprt migrate_expr_back_dispatch(const expr2tc &ref);

exprt migrate_expr_back(const expr2tc &ref)
{
  if (ref.get() == nullptr)
    return nil_exprt();

  expr_back_scopet scope;

  const expr2t *key = ref.get();
  auto cached = expr_back_cache.find(key);
  if (cached != expr_back_cache.end())
    return cached->second;

  exprt result = migrate_expr_back_dispatch(ref);
  return expr_back_cache.emplace(key, std::move(result)).first->second;
}

/// A cast's legacy form, with the base-conversion markers the adjust passes
/// dispatch on. A same-type cast carrying #derived_to_base is the wrapper
/// migrate_expr builds for a marker on a node that is not a cast, so the marker
/// goes back on the node itself rather than leaving an identity cast behind.
static exprt back_typecast(const typecast2t &ref2)
{
  if (!ref2.derived_to_base.empty() && ref2.type == ref2.from->type)
  {
    exprt marked = migrate_expr_back(ref2.from);
    marked.set("#derived_to_base", ref2.derived_to_base);
    // A dynamic_cast's typecast carries both markers at once
    // (clang_cpp_convert_vft.cpp), so the other one travels with it.
    if (ref2.base_to_derived)
      marked.set("#base_to_derived", true);
    return marked;
  }

  typecast_exprt new_expr(
    migrate_expr_back(ref2.from), migrate_type_back(ref2.type));
  new_expr.set("rounding_mode", migrate_expr_back(ref2.rounding_mode));
  if (!ref2.derived_to_base.empty())
    new_expr.set("#derived_to_base", ref2.derived_to_base);
  if (ref2.base_to_derived)
    new_expr.set("#base_to_derived", true);
  return new_expr;
}

/* The dispatch is a 122-arm jump table whose arms carry the decision points;
 * it is chained through `default:` into these continuations so each link
 * stays inside the complexity gate. Splitting by `default:` rather than by a
 * grouped router keeps every case label in exactly one place. */
static exprt migrate_expr_back_rest6(const expr2tc &ref)
{
  switch (ref->expr_id)
  {
  case expr2t::code_switch_case_id:
  {
    const code_switch_case2t &ref2 = to_code_switch_case2t(ref);
    code_switch_caset sc;
    if (ref2.is_default)
      sc.set_default(true);
    else
      sc.op0() = migrate_expr_back(ref2.case_op);
    if (!is_nil_expr(ref2.case_op_hi))
      sc.case_range_hi() = migrate_expr_back(ref2.case_op_hi);
    sc.op1() = migrate_expr_back(ref2.code);
    if (ref2.location.is_not_nil())
      sc.location() = ref2.location;
    return sc;
  }
  case expr2t::code_assert_id:
  {
    const code_assert2t &ref2 = to_code_assert2t(ref);
    exprt codeexpr("code", typet("code"));
    codeexpr.statement("assert");
    codeexpr.copy_to_operands(migrate_expr_back(ref2.guard));
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_assume_id:
  {
    const code_assume2t &ref2 = to_code_assume2t(ref);
    exprt codeexpr("code", typet("code"));
    codeexpr.statement("assume");
    codeexpr.copy_to_operands(migrate_expr_back(ref2.guard));
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::sideeffect_assign_id:
  {
    const sideeffect_assign2t &ref2 = to_sideeffect_assign2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt theexpr("sideeffect", thetype);
    theexpr.statement(ref2.op);
    exprt back_lhs = migrate_expr_back(ref2.lhs);
    if (ref2.member_init)
      back_lhs.set("#member_init", 1);
    theexpr.copy_to_operands(back_lhs, migrate_expr_back(ref2.rhs));
    if (ref2.location.is_not_nil())
      theexpr.location() = ref2.location;
    return theexpr;
  }
  case expr2t::code_cpp_catch_id:
  {
    const code_cpp_catch2t &ref2 = to_code_cpp_catch2t(ref);
    exprt codeexpr("code");
    codeexpr.statement("cpp-catch");
    irept::subt &exceptions = codeexpr.add("exception_list").get_sub();
    for (auto const &it : ref2.exception_list)
      exceptions.emplace_back(it);
    // Source-level try/catch: restore the try/handler operands and re-attach
    // each handler's "exception_id" (operands[1..N] parallel exception_list) so
    // convert_catch can rebuild the CATCH targets. The marker form has no
    // operands and falls straight through. The forward arm guarantees one id
    // per handler, i.e. operands == try-block + N handlers == exception_list+1.
    assert(
      ref2.operands.empty() ||
      ref2.operands.size() == ref2.exception_list.size() + 1);
    for (std::size_t i = 0; i < ref2.operands.size(); i++)
    {
      exprt op = migrate_expr_back(ref2.operands[i]);
      // The assert above is elided under -DNDEBUG (release builds), so this
      // bounds check is the actual guard against an out-of-range read when the
      // parallel-array invariant is somehow violated.
      if (i != 0 && i - 1 < ref2.exception_list.size())
        op.set("exception_id", ref2.exception_list[i - 1]);
      codeexpr.copy_to_operands(op);
    }
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::pointer_capability_id:
  {
    const pointer_capability2t &ref2 = to_pointer_capability2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt pointer_capval("pointer_capability", thetype);
    pointer_capval.copy_to_operands(migrate_expr_back(ref2.ptr_obj));
    return pointer_capval;
  }
  case expr2t::isinf_id:
  {
    const isinf2t &ref2 = to_isinf2t(ref);
    exprt back("isinf", bool_typet());
    back.copy_to_operands(migrate_expr_back(ref2.value));
    return back;
  }
  case expr2t::isnormal_id:
  {
    const isnormal2t &ref2 = to_isnormal2t(ref);
    exprt back("isnormal", bool_typet());
    back.copy_to_operands(migrate_expr_back(ref2.value));
    return back;
  }
  case expr2t::isfinite_id:
  {
    const isfinite2t &ref2 = to_isfinite2t(ref);
    exprt back("isfinite", bool_typet());
    back.copy_to_operands(migrate_expr_back(ref2.value));
    return back;
  }
  case expr2t::signbit_id:
  {
    const signbit2t &ref2 = to_signbit2t(ref);
    exprt back("signbit", bool_typet());
    back.copy_to_operands(migrate_expr_back(ref2.operand));
    return back;
  }
  case expr2t::popcount_id:
  {
    const popcount2t &ref2 = to_popcount2t(ref);
    exprt back("popcount", migrate_type_back(ref->type));
    back.copy_to_operands(migrate_expr_back(ref2.operand));
    return back;
  }
  case expr2t::bswap_id:
  {
    const bswap2t &ref2 = to_bswap2t(ref);
    exprt back("bswap", migrate_type_back(ref->type));
    back.copy_to_operands(migrate_expr_back(ref2.value));
    return back;
  }
  case expr2t::concat_id:
  {
    const concat2t &ref2 = to_concat2t(ref);
    exprt back("concat", migrate_type_back(ref2.type));
    back.copy_to_operands(migrate_expr_back(ref2.side_1));
    back.copy_to_operands(migrate_expr_back(ref2.side_2));
    return back;
  }
  case expr2t::extract_id:
  {
    const extract2t &ref2 = to_extract2t(ref);
    exprt back("extract", migrate_type_back(ref2.type));
    back.copy_to_operands(migrate_expr_back(ref2.from));

    back.set("upper", irep_idt(std::to_string(ref2.upper)));
    back.set("lower", irep_idt(std::to_string(ref2.lower)));
    return back;
  }
  case expr2t::capability_base_id:
  {
    const capability_base2t &ref2 = to_capability_base2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt op0 = migrate_expr_back(ref2.value);
    exprt theexpr("capability_base", thetype);
    theexpr.copy_to_operands(op0);
    return theexpr;
  }
  case expr2t::capability_top_id:
  {
    const capability_top2t &ref2 = to_capability_top2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt op0 = migrate_expr_back(ref2.value);
    exprt theexpr("capability_top", thetype);
    theexpr.copy_to_operands(op0);
    return theexpr;
  }
  case expr2t::bitcast_id:
  {
    const bitcast2t &ref2 = to_bitcast2t(ref);
    exprt back("bitcast", migrate_type_back(ref2.type));
    back.copy_to_operands(migrate_expr_back(ref2.from));
    return back;
  }
  case expr2t::forall_id:
  {
    const forall2t &ref2 = to_forall2t(ref);
    exprt back("forall", migrate_type_back(ref2.type));
    back.copy_to_operands(migrate_expr_back(ref2.side_1));
    back.copy_to_operands(migrate_expr_back(ref2.side_2));
    return back;
  }
  case expr2t::array_lambda_id:
  {
    const array_lambda2t &ref2 = to_array_lambda2t(ref);
    exprt back("array_lambda", migrate_type_back(ref2.type));
    back.copy_to_operands(migrate_expr_back(ref2.binder));
    back.copy_to_operands(migrate_expr_back(ref2.body));
    return back;
  }
  case expr2t::exists_id:
  {
    const exists2t &ref2 = to_exists2t(ref);
    exprt back("exists", migrate_type_back(ref2.type));
    back.copy_to_operands(migrate_expr_back(ref2.side_1));
    back.copy_to_operands(migrate_expr_back(ref2.side_2));
    return back;
  }
  case expr2t::new_object_id:
    return exprt("new_object", migrate_type_back(ref->type));
  default:

    log_error("Unrecognized expr in migrate_expr_back");
    abort();
  }
}

static exprt migrate_expr_back_rest5(const expr2tc &ref)
{
  switch (ref->expr_id)
  {
  case expr2t::code_while_id:
  {
    const code_while2t &ref2 = to_code_while2t(ref);
    exprt codeexpr("code", typet("code"));
    codeexpr.statement("while");
    codeexpr.operands().resize(2);
    codeexpr.op0() = migrate_expr_back(ref2.cond);
    codeexpr.op1() = migrate_expr_back(ref2.body);
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    if (ref2.pragma_unroll_count > 0)
      codeexpr.set("#pragma_unroll", std::to_string(ref2.pragma_unroll_count));
    return codeexpr;
  }
  case expr2t::code_dowhile_id:
  {
    const code_dowhile2t &ref2 = to_code_dowhile2t(ref);
    exprt codeexpr("code", typet("code"));
    codeexpr.statement("dowhile");
    codeexpr.operands().resize(2);
    codeexpr.op0() = migrate_expr_back(ref2.cond);
    codeexpr.op1() = migrate_expr_back(ref2.body);
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    if (ref2.pragma_unroll_count > 0)
      codeexpr.set("#pragma_unroll", std::to_string(ref2.pragma_unroll_count));
    return codeexpr;
  }
  case expr2t::code_for_id:
  {
    const code_for2t &ref2 = to_code_for2t(ref);
    exprt codeexpr("code", typet("code"));
    codeexpr.statement("for");
    codeexpr.operands().resize(4);
    codeexpr.op0() = migrate_expr_back(ref2.init);
    codeexpr.op1() = migrate_expr_back(ref2.cond);
    codeexpr.op2() = migrate_expr_back(ref2.iter);
    codeexpr.op3() = migrate_expr_back(ref2.body);
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    if (ref2.pragma_unroll_count > 0)
      codeexpr.set("#pragma_unroll", std::to_string(ref2.pragma_unroll_count));
    return codeexpr;
  }
  case expr2t::code_switch_id:
  {
    const code_switch2t &ref2 = to_code_switch2t(ref);
    exprt codeexpr("code", typet("code"));
    codeexpr.statement("switch");
    codeexpr.operands().resize(2);
    codeexpr.op0() = migrate_expr_back(ref2.value);
    codeexpr.op1() = migrate_expr_back(ref2.body);
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_break_id:
  {
    const code_break2t &ref2 = to_code_break2t(ref);
    exprt codeexpr("code", typet("code"));
    codeexpr.statement("break");
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_continue_id:
  {
    const code_continue2t &ref2 = to_code_continue2t(ref);
    exprt codeexpr("code", typet("code"));
    codeexpr.statement("continue");
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_label_id:
  {
    const code_label2t &ref2 = to_code_label2t(ref);
    exprt codeexpr("code", typet("code"));
    codeexpr.statement("label");
    codeexpr.set("label", ref2.label);
    codeexpr.copy_to_operands(migrate_expr_back(ref2.code));
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  default:
    return migrate_expr_back_rest6(ref);
  }
}

static exprt migrate_expr_back_rest4(const expr2tc &ref)
{
  switch (ref->expr_id)
  {
  case expr2t::code_cpp_del_array_id:
  {
    const code_cpp_del_array2t &ref2 = to_code_cpp_del_array2t(ref);
    exprt codeexpr("code");
    codeexpr.statement("cpp_delete[]");
    codeexpr.copy_to_operands(migrate_expr_back(ref2.operand));
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_cpp_delete_id:
  {
    const code_cpp_delete2t &ref2 = to_code_cpp_delete2t(ref);
    exprt codeexpr("code");
    codeexpr.statement("cpp_delete");
    codeexpr.copy_to_operands(migrate_expr_back(ref2.operand));
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_cpp_throw_id:
  {
    // Back-migrate to codet("cpp-throw") so that (a) is_code() is true for
    // goto_convert_block's non-code-operand guard, and (b) the dedicated
    // forward arm at "code" + "cpp-throw" (not the sideeffect arm) relifts
    // this back to code_cpp_throw2tc. Both sideeffect and code forms of
    // cpp-throw produce identical GOTO instructions via convert_throw.
    const code_cpp_throw2t &ref2 = to_code_cpp_throw2t(ref);
    exprt codeexpr("code");
    codeexpr.statement("cpp-throw");
    irept::subt &exceptions_thrown = codeexpr.add("exception_list").get_sub();

    for (auto const &it : ref2.exception_list)
      exceptions_thrown.emplace_back(it);

    if (!is_nil_expr(ref2.operand))
      codeexpr.copy_to_operands(migrate_expr_back(ref2.operand));
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  // V1 of the symbol-table V-track (esbmc/esbmc#4715): five expr2t kinds
  // were uncovered in this switch. Adding back-arms here -- and matching
  // forward arms in migrate_expr where needed -- lets
  // unit/util/migrate.test.cpp assert the IREP2 round-trip property on each
  // kind, which is the precondition for the value-side source-of-truth flip
  // (V2). The arms are dead code in the pipeline today; they become live when
  // V2 routes symbol values through them.
  case expr2t::code_block_id:
  {
    const code_block2t &ref2 = to_code_block2t(ref);
    exprt block("code");
    block.statement("block");
    for (auto const &op : ref2.operands)
      block.copy_to_operands(migrate_expr_back(op));
    if (ref2.location.is_not_nil())
      block.location() = ref2.location;
    if (ref2.end_location.is_not_nil())
      block.end_location(ref2.end_location);
    return block;
  }
  // V.4 structured control-flow code kinds (esbmc/esbmc#4715). Reproduce the
  // legacy structured codet operand layout (std_code.h) so the forward arm
  // above reads each sub-part back from the same slot.
  case expr2t::code_ifthenelse_id:
  {
    const code_ifthenelse2t &ref2 = to_code_ifthenelse2t(ref);
    exprt codeexpr("code", typet("code"));
    codeexpr.statement("ifthenelse");
    codeexpr.copy_to_operands(migrate_expr_back(ref2.cond));
    codeexpr.copy_to_operands(migrate_expr_back(ref2.then_case));
    // Mirror the Clang frontend: only add op2 when there is an else branch.
    // goto_convert checks op2().is_not_nil(), not the operand count.
    if (!is_nil_expr(ref2.else_case))
      codeexpr.copy_to_operands(migrate_expr_back(ref2.else_case));
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  default:
    return migrate_expr_back_rest5(ref);
  }
}

static exprt migrate_expr_back_rest3(const expr2tc &ref)
{
  switch (ref->expr_id)
  {
  case expr2t::code_dead_id:
  {
    const code_dead2t &ref2 = to_code_dead2t(ref);
    exprt codeexpr("code", code_typet());
    codeexpr.statement(irep_idt("dead"));
    typet thetype = migrate_type_back(ref2.type);
    exprt symbol = symbol_exprt(ref2.value, thetype);
    codeexpr.copy_to_operands(symbol);
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_printf_id:
  {
    const code_printf2t &ref2 = to_code_printf2t(ref);
    exprt codeexpr("code", code_typet());
    codeexpr.statement(irep_idt("printf"));
    for (auto const &it : ref2.operands)
      codeexpr.operands().push_back(migrate_expr_back(it));
    const char *bs_name = nullptr;
    switch (ref2.kind)
    {
    case printf_kindt::PRINTF:
      bs_name = "printf";
      break;
    case printf_kindt::FPRINTF:
      bs_name = "fprintf";
      break;
    case printf_kindt::DPRINTF:
      bs_name = "dprintf";
      break;
    case printf_kindt::SPRINTF:
      bs_name = "sprintf";
      break;
    case printf_kindt::VFPRINTF:
      bs_name = "vfprintf";
      break;
    case printf_kindt::SNPRINTF:
      bs_name = "snprintf";
      break;
    case printf_kindt::VPRINTF:
      bs_name = "vprintf";
      break;
    case printf_kindt::VSPRINTF:
      bs_name = "vsprintf";
      break;
    case printf_kindt::VSNPRINTF:
      bs_name = "vsnprintf";
      break;
    case printf_kindt::ASPRINTF:
      bs_name = "asprintf";
      break;
    case printf_kindt::VASPRINTF:
      bs_name = "vasprintf";
      break;
    }
    codeexpr.base_name(bs_name);
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_expression_id:
  {
    const code_expression2t &ref2 = to_code_expression2t(ref);
    exprt codeexpr("code", code_typet());
    codeexpr.statement(irep_idt("expression"));
    exprt op0 = migrate_expr_back(ref2.operand);
    codeexpr.copy_to_operands(op0);
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_return_id:
  {
    const code_return2t &ref2 = to_code_return2t(ref);
    exprt codeexpr("code", code_typet());
    codeexpr.statement(irep_idt("return"));
    exprt op0 = migrate_expr_back(ref2.operand);
    codeexpr.copy_to_operands(op0);
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_skip_id:
  {
    const code_skip2t &ref2 = to_code_skip2t(ref);
    exprt codeexpr("code", code_typet());
    codeexpr.statement("skip");
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_free_id:
  {
    const code_free2t &ref2 = to_code_free2t(ref);
    exprt codeexpr("code", code_typet());
    codeexpr.statement(irep_idt("free"));
    exprt op0 = migrate_expr_back(ref2.operand);
    codeexpr.copy_to_operands(op0);
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::object_descriptor_id:
  {
    const object_descriptor2t &ref2 = to_object_descriptor2t(ref);
    typet thetype = migrate_type_back(ref2.type);
    exprt obj("object_descriptor", thetype);
    exprt op0 = migrate_expr_back(ref2.object);
    exprt op1 = migrate_expr_back(ref2.offset);
    obj.copy_to_operands(op0, op1);
    return obj;
  }
  case expr2t::code_function_call_id:
  {
    const code_function_call2t &ref2 = to_code_function_call2t(ref);
    exprt codeexpr("code", code_typet());
    codeexpr.statement(irep_idt("function_call"));
    exprt op0 = migrate_expr_back(ref2.ret);
    exprt op1 = migrate_expr_back(ref2.function);
    exprt op2("arguments");
    codeexpr.copy_to_operands(op0, op1, op2);
    exprt &args = codeexpr.op2();
    for (auto const &it : ref2.operands)
      args.operands().push_back(migrate_expr_back(it));
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_comma_id:
  {
    const code_comma2t &ref2 = to_code_comma2t(ref);
    exprt codeexpr("comma", migrate_type_back(ref2.type));
    codeexpr.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return codeexpr;
  }
  case expr2t::invalid_pointer_id:
  {
    const invalid_pointer2t &ref2 = to_invalid_pointer2t(ref);
    exprt theexpr("invalid-pointer", bool_typet());
    theexpr.copy_to_operands(migrate_expr_back(ref2.ptr_obj));
    return theexpr;
  }
  case expr2t::code_goto_id:
  {
    const code_goto2t &ref2 = to_code_goto2t(ref);
    exprt codeexpr("code", code_typet());
    codeexpr.statement(irep_idt("goto"));
    codeexpr.set("destination", ref2.target);
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_asm_id:
  {
    const code_asm2t &ref2 = to_code_asm2t(ref);
    exprt codeexpr("code", migrate_type_back(ref2.type));
    codeexpr.statement(irep_idt("asm"));
    // Don't actually set a piece of assembly as the operand here; it serves
    // no purpose.
    codeexpr.operands().resize(1);
    codeexpr.op0() = exprt("string-constant");
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  default:
    return migrate_expr_back_rest4(ref);
  }
}

static exprt migrate_expr_back_rest2(const expr2tc &ref)
{
  switch (ref->expr_id)
  {
  case expr2t::with_id:
  {
    const with2t &ref2 = to_with2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt with("with", thetype);

    exprt memb_name;
    if (is_constant_string2t(ref2.update_field))
    {
      const constant_string2t &string_ref =
        to_constant_string2t(ref2.update_field);
      memb_name = exprt("member_name");
      memb_name.component_name(string_ref.value);
    }
    else
    {
      memb_name = migrate_expr_back(ref2.update_field);
    }

    with.copy_to_operands(
      migrate_expr_back(ref2.source_value),
      memb_name,
      migrate_expr_back(ref2.update_value));
    return with;
  }
  case expr2t::member_id:
  {
    const member2t &ref2 = to_member2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt member("member", thetype);
    member.set("component_name", ref2.member);
    exprt member_name("member_name");
    member.copy_to_operands(migrate_expr_back(ref2.source_value));
    return member;
  }
  case expr2t::member_ref_id:
  {
    const member_ref2t &ref2 = to_member_ref2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt member_ref("member_ref", thetype);
    member_ref.set("component_name", ref2.member);
    return member_ref;
  }
  case expr2t::ptr_mem_id:
  {
    const ptr_mem2t &ref2 = to_ptr_mem2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt ptrmem("ptr_mem", thetype);
    ptrmem.copy_to_operands(
      migrate_expr_back(ref2.source_value),
      migrate_expr_back(ref2.member_pointer));
    return ptrmem;
  }
  case expr2t::index_id:
  {
    const index2t &ref2 = to_index2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt index("index", thetype);
    index.copy_to_operands(
      migrate_expr_back(ref2.source_value), migrate_expr_back(ref2.index));
    return index;
  }
  case expr2t::isnan_id:
  {
    const isnan2t &ref2 = to_isnan2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt isnan("isnan", thetype);
    isnan.copy_to_operands(migrate_expr_back(ref2.value));
    return isnan;
  }
  case expr2t::overflow_id:
  {
    const overflow2t &ref2 = to_overflow2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt theexpr;
    theexpr.type() = std::move(thetype);
    if (is_add2t(ref2.operand))
    {
      theexpr.id("overflow-+");
      const add2t &addref = to_add2t(ref2.operand);
      theexpr.copy_to_operands(
        migrate_expr_back(addref.side_1), migrate_expr_back(addref.side_2));
    }
    else if (is_sub2t(ref2.operand))
    {
      theexpr.id("overflow--");
      const sub2t &subref = to_sub2t(ref2.operand);
      theexpr.copy_to_operands(
        migrate_expr_back(subref.side_1), migrate_expr_back(subref.side_2));
    }
    else if (is_mul2t(ref2.operand))
    {
      theexpr.id("overflow-*");
      const mul2t &mulref = to_mul2t(ref2.operand);
      theexpr.copy_to_operands(
        migrate_expr_back(mulref.side_1), migrate_expr_back(mulref.side_2));
    }
    else if (is_div2t(ref2.operand))
    {
      theexpr.id("overflow-/");
      const div2t &divref = to_div2t(ref2.operand);
      theexpr.copy_to_operands(
        migrate_expr_back(divref.side_1), migrate_expr_back(divref.side_2));
    }
    else if (is_modulus2t(ref2.operand))
    {
      theexpr.id("overflow-mod");
      const modulus2t &divref = to_modulus2t(ref2.operand);
      theexpr.copy_to_operands(
        migrate_expr_back(divref.side_1), migrate_expr_back(divref.side_2));
    }
    else if (is_shl2t(ref2.operand))
    {
      theexpr.id("overflow-shl");
      const shl2t &divref = to_shl2t(ref2.operand);
      theexpr.copy_to_operands(
        migrate_expr_back(divref.side_1), migrate_expr_back(divref.side_2));
    }
    else
    {
      log_error("Invalid operand to overflow2t when backmigrating");
      abort();
    }
    return theexpr;
  }
  case expr2t::overflow_cast_id:
  {
    const overflow_cast2t &ref2 = to_overflow_cast2t(ref);
    char buffer[32];
    snprintf(buffer, 31, "%d", ref2.bits);
    buffer[31] = '\0';

    irep_idt tmp("overflow-typecast-" + std::string(buffer));
    exprt theexpr(tmp);
    typet thetype = migrate_type_back(ref->type);
    theexpr.type() = std::move(thetype);
    theexpr.copy_to_operands(migrate_expr_back(ref2.operand));
    return theexpr;
  }
  case expr2t::overflow_neg_id:
  {
    const overflow_neg2t &ref2 = to_overflow_neg2t(ref);
    exprt theexpr("overflow-unary-");
    typet thetype = migrate_type_back(ref->type);
    theexpr.type() = std::move(thetype);
    theexpr.copy_to_operands(migrate_expr_back(ref2.operand));
    return theexpr;
  }
  case expr2t::invalid_id:
  {
    typet thetype = migrate_type_back(ref->type);
    const exprt theexpr("invalid", thetype);
    return theexpr;
  }
  case expr2t::unknown_id:
  {
    typet thetype = migrate_type_back(ref->type);
    const exprt theexpr("unknown", thetype);
    return theexpr;
  }
  case expr2t::null_object_id:
  {
    typet thetype = migrate_type_back(ref->type);
    const exprt theexpr("NULL-object", thetype);
    return theexpr;
  }
  case expr2t::dynamic_object_id:
  {
    const dynamic_object2t &ref2 = to_dynamic_object2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt op0 = migrate_expr_back(ref2.instance);
    exprt op1;
    if (ref2.invalid)
      op1 = true_exprt();
    else
      op1 = false_exprt();
    exprt theexpr("dynamic_object", thetype);
    theexpr.copy_to_operands(op0, op1);
    return theexpr;
  }
  case expr2t::dereference_id:
  {
    const dereference2t &ref2 = to_dereference2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt op0 = migrate_expr_back(ref2.value);
    exprt theexpr("dereference", thetype);
    theexpr.copy_to_operands(op0);
    return theexpr;
  }
  case expr2t::valid_object_id:
  {
    const valid_object2t &ref2 = to_valid_object2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt op0 = migrate_expr_back(ref2.value);
    exprt theexpr("valid_object", thetype);
    theexpr.copy_to_operands(op0);
    return theexpr;
  }
  case expr2t::races_check_id:
  {
    const races_check2t &ref2 = to_races_check2t(ref);
    // bool type
    typet thetype = migrate_type_back(ref->type);
    // op0 is address of variable
    exprt op0 = migrate_expr_back(ref2.value);
    exprt theexpr("races_check", thetype);
    theexpr.copy_to_operands(op0);
    return theexpr;
  }
  case expr2t::isinstance_id:
  {
    const isinstance2t &ins = to_isinstance2t(ref);
    exprt back("isinstance", bool_typet());
    back.copy_to_operands(migrate_expr_back(ins.side_1));
    back.copy_to_operands(migrate_expr_back(ins.side_2));
    return back;
  }
  case expr2t::hasattr_id:
  {
    const hasattr2t &ha = to_hasattr2t(ref);
    exprt back("hasattr", bool_typet());
    back.copy_to_operands(migrate_expr_back(ha.side_1));
    back.copy_to_operands(migrate_expr_back(ha.side_2));
    return back;
  }
  case expr2t::isnone_id:
  {
    const isnone2t &isn = to_isnone2t(ref);
    exprt back("isnone", bool_typet());
    back.copy_to_operands(migrate_expr_back(isn.side_1));
    back.copy_to_operands(migrate_expr_back(isn.side_2));
    return back;
  }
  case expr2t::deallocated_obj_id:
  {
    const deallocated_obj2t &ref2 = to_deallocated_obj2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt op0 = migrate_expr_back(ref2.value);
    exprt theexpr("deallocated_object", thetype);
    theexpr.copy_to_operands(op0);
    return theexpr;
  }
  case expr2t::dynamic_size_id:
  {
    const dynamic_size2t &ref2 = to_dynamic_size2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt op0 = migrate_expr_back(ref2.value);
    exprt theexpr("dynamic_size", thetype);
    theexpr.copy_to_operands(op0);
    return theexpr;
  }
  case expr2t::sideeffect_id:
    return back_sideeffect(ref);
  case expr2t::code_assign_id:
  {
    const code_assign2t &ref2 = to_code_assign2t(ref);
    exprt codeexpr("code", code_typet());
    codeexpr.statement(irep_idt("assign"));
    exprt op0 = migrate_expr_back(ref2.target);
    exprt op1 = migrate_expr_back(ref2.source);
    codeexpr.copy_to_operands(op0, op1);
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  case expr2t::code_decl_id:
  {
    const code_decl2t &ref2 = to_code_decl2t(ref);
    exprt codeexpr("code", code_typet());
    codeexpr.statement(irep_idt("decl"));
    typet thetype = migrate_type_back(ref2.type);
    exprt symbol = symbol_exprt(ref2.value, thetype);
    codeexpr.copy_to_operands(symbol);
    if (!is_nil_expr(ref2.init))
      codeexpr.copy_to_operands(migrate_expr_back(ref2.init));
    if (ref2.location.is_not_nil())
      codeexpr.location() = ref2.location;
    return codeexpr;
  }
  default:
    return migrate_expr_back_rest3(ref);
  }
}

static exprt migrate_expr_back_dispatch(const expr2tc &ref)
{
  switch (ref->expr_id)
  {
  case expr2t::constant_int_id:
  {
    const constant_int2t &ref2 = to_constant_int2t(ref);
    typet thetype = migrate_type_back(ref->type);
    constant_exprt theexpr(thetype);
    unsigned int width = atoi(thetype.width().as_string().c_str());
    theexpr.set_value(integer2binary(ref2.value, width));
    return with_cformat(std::move(theexpr), ref2.cformat);
  }
  case expr2t::sizeof_id:
  {
    // Rebuild the legacy `sizeof` exprt: op0 a type_exprt carrying the measured
    // type T, op1 the byte-size value (esbmc/esbmc#5337).
    const sizeof2t &ref2 = to_sizeof2t(ref);
    exprt theexpr("sizeof", migrate_type_back(ref->type));
    theexpr.copy_to_operands(type_exprt(migrate_type_back(ref2.sizeof_type)));
    theexpr.copy_to_operands(migrate_expr_back(ref2.value));
    return theexpr;
  }
  case expr2t::constant_fixedbv_id:
  {
    return to_constant_fixedbv2t(ref).value.to_expr();
  }
  case expr2t::constant_floatbv_id:
  {
    const constant_floatbv2t &ref2 = to_constant_floatbv2t(ref);
    return with_cformat(ref2.value.to_expr(), ref2.cformat);
  }
  case expr2t::constant_bool_id:
  {
    const constant_bool2t &ref2 = to_constant_bool2t(ref);
    if (ref2.value)
      return true_exprt();

    return false_exprt();
  }
  case expr2t::constant_string_id:
  {
    const constant_string2t &ref2 = to_constant_string2t(ref);
    exprt thestring("string-constant");

    typet thetype = migrate_type_back(ref->type);

    thestring.type() = thetype;
    thestring.set("value", irep_idt(ref2.value));

    irep_idt kind;
    switch (ref2.kind)
    {
    case constant_string_kindt::DEFAULT:
      kind = string_constantt::k_default;
      break;
    case constant_string_kindt::WIDE:
      kind = string_constantt::k_wide;
      break;
    case constant_string_kindt::UNICODE:
      kind = string_constantt::k_unicode;
      break;
    }
    assert(!kind.empty());
    thestring.set("kind", kind);

    return thestring;
  }
  case expr2t::constant_struct_id:
  {
    const constant_struct2t &ref2 = to_constant_struct2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt thestruct("struct", thetype);
    for (auto const &it : ref2.datatype_members)
      thestruct.operands().push_back(migrate_expr_back(it));
    return thestruct;
  }
  case expr2t::constant_union_id:
  {
    const constant_union2t &ref2 = to_constant_union2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt theunion("union", thetype);
    for (auto const &it : ref2.datatype_members)
      theunion.operands().push_back(migrate_expr_back(it));
    theunion.component_name(ref2.init_field);
    return theunion;
  }
  case expr2t::constant_array_id:
  {
    const constant_array2t &ref2 = to_constant_array2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt thearray("constant", thetype);
    for (auto const &it : ref2.datatype_members)
      thearray.operands().push_back(migrate_expr_back(it));
    return thearray;
  }
  case expr2t::constant_vector_id:
  {
    const constant_vector2t &ref2 = to_constant_vector2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt thearray("constant", thetype);
    for (auto const &it : ref2.datatype_members)
      thearray.operands().push_back(migrate_expr_back(it));
    return thearray;
  }
  case expr2t::constant_array_of_id:
  {
    const constant_array_of2t &ref2 = to_constant_array_of2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt thearray("array_of", thetype);
    exprt initializer = migrate_expr_back(ref2.initializer);
    thearray.operands().push_back(initializer);
    return thearray;
  }
  case expr2t::symbol_id:
  {
    const symbol2t &ref2 = to_symbol2t(ref);
    typet thetype = migrate_type_back(ref->type);
    if (has_prefix(ref2.thename.as_string(), "nondet$"))
    {
      exprt thesym("nondet_symbol", thetype);
      thesym.identifier(
        irep_idt(std::string(ref2.get_symbol_name().c_str() + 7)));
      return thesym;
    }
    if (ref2.thename == "NULL")
    {
      // Special case.
      constant_exprt const_expr(migrate_type_back(ref2.type));
      const_expr.set_value(ref2.get_symbol_name());
      return const_expr;
    }
    else if (ref2.thename == "INVALID")
    {
      exprt invalid("invalid-object", pointer_typet(empty_typet()));
      return invalid;
    }
    else
    {
      return symbol_exprt(ref2.get_symbol_name(), thetype);
    }
  }
  case expr2t::typecast_id:
    return back_typecast(to_typecast2t(ref));
  case expr2t::nearbyint_id:
  {
    const nearbyint2t &ref2 = to_nearbyint2t(ref);
    typet thetype = migrate_type_back(ref->type);

    exprt new_expr("nearbyint", thetype);
    new_expr.copy_to_operands(migrate_expr_back(ref2.from));
    new_expr.set("rounding_mode", migrate_expr_back(ref2.rounding_mode));
    return new_expr;
  }
  case expr2t::if_id:
  {
    const if2t &ref2 = to_if2t(ref);
    typet thetype = migrate_type_back(ref->type);
    if_exprt theif(
      migrate_expr_back(ref2.cond),
      migrate_expr_back(ref2.true_value),
      migrate_expr_back(ref2.false_value));
    theif.type() = std::move(thetype);
    if (ref2.location.is_not_nil())
      theif.location() = ref2.location;
    return theif;
  }
  case expr2t::equality_id:
  {
    const equality2t &ref2 = to_equality2t(ref);
    return equality_exprt(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
  }
  case expr2t::notequal_id:
  {
    const notequal2t &ref2 = to_notequal2t(ref);
    exprt notequal("notequal", bool_typet());
    notequal.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return notequal;
  }
  case expr2t::lessthan_id:
  {
    const lessthan2t &ref2 = to_lessthan2t(ref);
    exprt lessthan("<", bool_typet());
    lessthan.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return lessthan;
  }
  case expr2t::greaterthan_id:
  {
    const greaterthan2t &ref2 = to_greaterthan2t(ref);
    exprt greaterthan(">", bool_typet());
    greaterthan.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return greaterthan;
  }
  case expr2t::lessthanequal_id:
  {
    const lessthanequal2t &ref2 = to_lessthanequal2t(ref);
    exprt lessthanequal("<=", bool_typet());
    lessthanequal.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return lessthanequal;
  }
  case expr2t::greaterthanequal_id:
  {
    const greaterthanequal2t &ref2 = to_greaterthanequal2t(ref);
    exprt greaterthanequal(">=", bool_typet());
    greaterthanequal.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return greaterthanequal;
  }
  case expr2t::cmp_three_way_id:
  {
    const cmp_three_way2t &ref2 = to_cmp_three_way2t(ref);
    exprt cmp(exprt::i_cmp_three_way, migrate_type_back(ref2.type));
    cmp.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return cmp;
  }
  case expr2t::not_id:
  {
    const not2t &ref2 = to_not2t(ref);
    return not_exprt(migrate_expr_back(ref2.value));
  }
  case expr2t::and_id:
  {
    const and2t &ref2 = to_and2t(ref);
    exprt andval("and", bool_typet());
    andval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return andval;
  }
  case expr2t::or_id:
  {
    const or2t &ref2 = to_or2t(ref);
    exprt orval("or", bool_typet());
    orval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return orval;
  }
  case expr2t::xor_id:
  {
    const xor2t &ref2 = to_xor2t(ref);
    exprt xorval("xor", bool_typet());
    xorval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return xorval;
  }
  case expr2t::implies_id:
  {
    const implies2t &ref2 = to_implies2t(ref);
    exprt impliesval("=>", bool_typet());
    impliesval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return impliesval;
  }
  case expr2t::bitand_id:
  {
    const bitand2t &ref2 = to_bitand2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt bitandval("bitand", thetype);
    bitandval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return bitandval;
  }
  case expr2t::bitor_id:
  {
    const bitor2t &ref2 = to_bitor2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt bitorval("bitor", thetype);
    bitorval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return bitorval;
  }
  case expr2t::bitxor_id:
  {
    const bitxor2t &ref2 = to_bitxor2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt bitxorval("bitxor", thetype);
    bitxorval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return bitxorval;
  }
  case expr2t::bitnot_id:
  {
    const bitnot2t &ref2 = to_bitnot2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt bitnotval("bitnot", thetype);
    bitnotval.copy_to_operands(migrate_expr_back(ref2.value));
    return bitnotval;
  }
  case expr2t::lshr_id:
  {
    const lshr2t &ref2 = to_lshr2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt lshrval("lshr", thetype);
    lshrval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return lshrval;
  }
  case expr2t::neg_id:
  {
    const neg2t &ref2 = to_neg2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt neg("unary-", thetype);
    neg.copy_to_operands(migrate_expr_back(ref2.value));
    return neg;
  }
  case expr2t::abs_id:
  {
    const abs2t &ref2 = to_abs2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt abs("abs", thetype);
    abs.copy_to_operands(migrate_expr_back(ref2.value));
    return abs;
  }
  case expr2t::add_id:
  {
    const add2t &ref2 = to_add2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt addval("+", thetype);
    addval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return addval;
  }
  case expr2t::sub_id:
  {
    const sub2t &ref2 = to_sub2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt subval("-", thetype);
    subval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return subval;
  }
  case expr2t::mul_id:
  {
    const mul2t &ref2 = to_mul2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt mulval("*", thetype);
    mulval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return mulval;
  }
  case expr2t::div_id:
  {
    const div2t &ref2 = to_div2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt divval("/", thetype);
    divval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return divval;
  }
  case expr2t::ieee_add_id:
  {
    const ieee_add2t &ref2 = to_ieee_add2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt addval("ieee_add", thetype);
    addval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));

    // Add rounding mode
    addval.set("rounding_mode", migrate_expr_back(ref2.rounding_mode));
    return addval;
  }
  case expr2t::ieee_sub_id:
  {
    const ieee_sub2t &ref2 = to_ieee_sub2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt subval("ieee_sub", thetype);
    subval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));

    // Add rounding mode
    subval.set("rounding_mode", migrate_expr_back(ref2.rounding_mode));
    return subval;
  }
  case expr2t::ieee_mul_id:
  {
    const ieee_mul2t &ref2 = to_ieee_mul2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt mulval("ieee_mul", thetype);
    mulval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));

    // Add rounding mode
    mulval.set("rounding_mode", migrate_expr_back(ref2.rounding_mode));
    return mulval;
  }
  case expr2t::ieee_div_id:
  {
    const ieee_div2t &ref2 = to_ieee_div2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt divval("ieee_div", thetype);
    divval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));

    // Add rounding mode
    divval.set("rounding_mode", migrate_expr_back(ref2.rounding_mode));
    return divval;
  }
  case expr2t::ieee_rem_id:
  {
    const ieee_rem2t &ref2 = to_ieee_rem2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt remval("ieee_rem", thetype);
    remval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return remval;
  }
  case expr2t::ieee_fma_id:
  {
    const ieee_fma2t &ref2 = to_ieee_fma2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt fmaval("ieee_fma", thetype);
    fmaval.copy_to_operands(
      migrate_expr_back(ref2.value_1),
      migrate_expr_back(ref2.value_2),
      migrate_expr_back(ref2.value_3));

    // Add rounding mode
    fmaval.set("rounding_mode", migrate_expr_back(ref2.rounding_mode));
    return fmaval;
  }
  case expr2t::ieee_sqrt_id:
  {
    const ieee_sqrt2t &ref2 = to_ieee_sqrt2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt fmaval("ieee_sqrt", thetype);
    fmaval.copy_to_operands(migrate_expr_back(ref2.value));

    // Add rounding mode
    fmaval.set("rounding_mode", migrate_expr_back(ref2.rounding_mode));
    return fmaval;
  }
  case expr2t::modulus_id:
  {
    const modulus2t &ref2 = to_modulus2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt modval("mod", thetype);
    modval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return modval;
  }
  case expr2t::shl_id:
  {
    const shl2t &ref2 = to_shl2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt shlval("shl", thetype);
    shlval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return shlval;
  }
  case expr2t::ashr_id:
  {
    const ashr2t &ref2 = to_ashr2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt ashrval("ashr", thetype);
    ashrval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return ashrval;
  }
  case expr2t::same_object_id:
  {
    const same_object2t &ref2 = to_same_object2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt same_objectval("same-object", thetype);
    same_objectval.copy_to_operands(
      migrate_expr_back(ref2.side_1), migrate_expr_back(ref2.side_2));
    return same_objectval;
  }
  case expr2t::pointer_offset_id:
  {
    const pointer_offset2t &ref2 = to_pointer_offset2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt pointer_offsetval("pointer_offset", thetype);
    pointer_offsetval.copy_to_operands(migrate_expr_back(ref2.ptr_obj));
    return pointer_offsetval;
  }
  case expr2t::pointer_object_id:
  {
    const pointer_object2t &ref2 = to_pointer_object2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt pointer_objectval("pointer_object", thetype);
    pointer_objectval.copy_to_operands(migrate_expr_back(ref2.ptr_obj));
    return pointer_objectval;
  }
  case expr2t::address_of_id:
  {
    const address_of2t &ref2 = to_address_of2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt address_ofval("address_of", thetype);
    address_ofval.copy_to_operands(migrate_expr_back(ref2.ptr_obj));
    set_implicit_flag(address_ofval, ref2.implicit);
    return address_ofval;
  }
  case expr2t::byte_extract_id:
  {
    const byte_extract2t &ref2 = to_byte_extract2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt byte_extract(
      ref2.big_endian ? "byte_extract_big_endian"
                      : "byte_extract_little_endian",
      thetype);
    byte_extract.copy_to_operands(
      migrate_expr_back(ref2.source_value),
      migrate_expr_back(ref2.source_offset));
    return byte_extract;
  }
  case expr2t::byte_update_id:
  {
    const byte_update2t &ref2 = to_byte_update2t(ref);
    typet thetype = migrate_type_back(ref->type);
    exprt byte_update(
      ref2.big_endian ? "byte_update_big_endian" : "byte_update_little_endian",
      thetype);
    byte_update.copy_to_operands(
      migrate_expr_back(ref2.source_value),
      migrate_expr_back(ref2.source_offset),
      migrate_expr_back(ref2.update_value));
    return byte_update;
  }
  default:
    return migrate_expr_back_rest2(ref);
  }
}

void migrate_census(const contextt &context)
{
  unsigned long symbols = 0;
  unsigned long values = 0;
  unsigned long failures = 0;
  // The kind tally is what stops the census being vacuous: a count of symbols
  // or values is identical on either representation, so swapping get_type2()
  // for get_type() would migrate nothing and print the same line. A type_id
  // exists only on the IREP2 side.
  std::set<unsigned> kinds;
  context.foreach_operand_in_order(
    [&symbols, &values, &failures, &kinds](const symbolt &s) {
      ++symbols;
      try
      {
        kinds.insert(static_cast<unsigned>(s.get_type2()->type_id));
        if (!is_nil_expr(s.get_value2()))
          ++values;
      }
      catch (const std::string &e)
      {
        ++failures;
        log_error("IREP2 migrate census: {} on symbol {}", e, s.id);
      }
    });
  log_status(
    "IREP2 migrate census: {} symbols, {} values migrated, {} type kinds, {} "
    "failures",
    symbols,
    values,
    kinds.size(),
    failures);
}
