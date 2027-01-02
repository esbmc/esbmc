#include <irep2/irep2_utils.h>
#include <irep2/irep2_dispatch.h>
#include <algorithm>
#include <util/lang/c_types.h>
#include <util/irep/pad_names.h>

void make_not(expr2tc &expr)
{
  if (is_true(expr))
  {
    expr = gen_false_expr();
    return;
  }

  if (is_false(expr))
  {
    expr = gen_true_expr();
    return;
  }

  expr2tc new_expr;
  if (is_not2t(expr))
    new_expr = to_not2t(expr).value;
  else
    new_expr = not2tc(expr);

  expr.swap(new_expr);
}

expr2tc conjunction(std::vector<expr2tc> cs)
{
  if (cs.empty())
    return gen_true_expr();

  expr2tc res = cs[0];
  for (std::size_t i = 1; i < cs.size(); ++i)
    res = and2tc(res, cs[i]);

  return res;
}

expr2tc disjunction(std::vector<expr2tc> cs)
{
  if (cs.empty())
    return gen_true_expr();

  expr2tc res = cs[0];
  for (std::size_t i = 1; i < cs.size(); ++i)
    res = or2tc(res, cs[i]);

  return res;
}

expr2tc gen_nondet(const type2tc &type)
{
  return sideeffect2tc(
    type,
    expr2tc(),
    expr2tc(),
    std::vector<expr2tc>(),
    type2tc(),
    sideeffect2t::allockind::nondet);
}

bool mentions_symbol(const expr2tc &e, const irep_idt &id)
{
  if (is_nil_expr(e))
    return false;
  if (is_symbol_named(e, id))
    return true;
  bool found = false;
  e->foreach_operand(
    [&](const expr2tc &op) { found = found || mentions_symbol(op, id); });
  return found;
}

irep_idt input_without_va_list(const irep_idt &function)
{
  const std::string &id = function.as_string();
  if (id != "c:@F@vscanf" && id != "c:@F@vsscanf" && id != "c:@F@vfscanf")
    return irep_idt();
  return "c:@F@" + id.substr(std::size("c:@F@v") - 1);
}

bool contains_sideeffect(const expr2tc &e)
{
  if (is_nil_expr(e))
    return false;
  if (is_sideeffect2t(e))
    return true;
  bool found = false;
  e->foreach_operand(
    [&found](const expr2tc &op) { found = found || contains_sideeffect(op); });
  return found;
}

bool has_quantifier(const expr2tc &e)
{
  if (is_nil_expr(e))
    return false;
  if (is_forall2t(e) || is_exists2t(e))
    return true;
  bool found = false;
  e->foreach_operand(
    [&found](const expr2tc &op) { found = found || has_quantifier(op); });
  return found;
}

bool has_dereference(const expr2tc &e)
{
  if (is_nil_expr(e))
    return false;
  bool found = is_dereference2t(e);
  e->foreach_operand(
    [&found](const expr2tc &op) { found = found || has_dereference(op); });
  return found;
}

bool layable(const type2tc &t)
{
  if (!is_array_type(t))
    return true;
  const array_type2t &a = to_array_type(t);
  return !a.size_is_infinite && is_constant_int2t(a.array_size) &&
         !to_constant_int2t(a.array_size).value.is_zero();
}

expr2tc gen_zero(const type2tc &type, bool array_as_array_of)
{
  switch (type->type_id)
  {
  case type2t::bool_id:
    return gen_false_expr();

  case type2t::unsignedbv_id:
  case type2t::signedbv_id:
    return constant_int2tc(type, BigInt(0));

  case type2t::fixedbv_id:
    return constant_fixedbv2tc(fixedbvt(fixedbv_spect(to_fixedbv_type(type))));

  case type2t::floatbv_id:
    return constant_floatbv2tc(
      ieee_floatt(ieee_float_spect(to_floatbv_type(type))));

  case type2t::vector_id:
  {
    auto vec_type = to_vector_type(type);
    assert(is_constant_int2t(vec_type.array_size));
    auto s = to_constant_int2t(vec_type.array_size);

    std::vector<expr2tc> members;
    for (long int i = 0; i < s.as_long(); i++)
      members.push_back(
        gen_zero(to_vector_type(type).subtype, array_as_array_of));

    return constant_vector2tc(type, members);
  }
  case type2t::array_id:
  {
    auto arr_type = to_array_type(type);

    if (array_as_array_of || !is_constant_int2t(arr_type.array_size))
      return constant_array_of2tc(type, gen_zero(arr_type.subtype));

    auto s = to_constant_int2t(arr_type.array_size);

    std::vector<expr2tc> members;
    for (long int i = 0; i < s.as_long(); i++)
      members.push_back(
        gen_zero(to_array_type(type).subtype, array_as_array_of));

    return constant_array2tc(type, members);
  }

  case type2t::pointer_id:
    return symbol2tc(type, "NULL");

  case type2t::struct_id:
  {
    auto struct_type = to_struct_type(type);

    std::vector<expr2tc> members;
    members.reserve(struct_type.members.size());
    for (auto const &member_type : struct_type.members)
      members.push_back(gen_zero(member_type, array_as_array_of));

    return constant_struct2tc(type, members);
  }

  case type2t::union_id:
  {
    auto union_type = to_union_type(type);

    if (is_empty_union(type))
      return constant_union2tc(type, irep_idt{}, std::vector<expr2tc>{});

    std::vector<expr2tc> members = {
      gen_zero(union_type.members.front(), array_as_array_of)};

    return constant_union2tc(type, union_type.member_names.front(), members);
  }

  case type2t::complex_id:
  {
    // C11 6.2.5p13: the (real, imag) pair, both of the element type.
    const expr2tc zero =
      gen_zero(to_complex_type(type).subtype, array_as_array_of);
    std::vector<expr2tc> members = {zero, zero};
    return constant_struct2tc(type, members);
  }

  default:
    break;
  }

  log_error("Can't generate zero for type {}", get_type_id(type));
  abort();
}

expr2tc gen_one(const type2tc &type)
{
  switch (type->type_id)
  {
  case type2t::bool_id:
    return gen_true_expr();

  case type2t::unsignedbv_id:
  case type2t::signedbv_id:
    return constant_int2tc(type, BigInt(1));

  case type2t::fixedbv_id:
  {
    fixedbvt f(fixedbv_spect(to_fixedbv_type(type)));
    f.from_integer(BigInt(1));
    return constant_fixedbv2tc(f);
  }

  case type2t::floatbv_id:
  {
    ieee_floatt f(ieee_float_spect(to_floatbv_type(type)));
    f.from_integer(BigInt(1));
    return constant_floatbv2tc(f);
  }

  default:
    break;
  }

  log_error("Can't generate one for type {}", get_type_id(type));
  abort();
}

expr2tc distribute_vector_operation(
  expr2t::expr_ids id,
  const expr2tc &op1,
  const expr2tc &op2,
  const expr2tc &rm)
{
#ifndef NDEBUG
  assert(is_vector_type(op1) || (op2 && is_vector_type(op2)));
#endif
  auto is_op1_vector = is_vector_type(op1);
  auto vector_length = is_op1_vector ? to_vector_type(op1->type).array_size
                                     : to_vector_type(op2->type).array_size;
  assert(is_constant_int2t(vector_length));

  auto result = is_op1_vector ? gen_zero(op1->type) : gen_zero(op2->type);

  for (size_t i = 0; i < to_constant_int2t(vector_length).as_ulong(); i++)
  {
    BigInt position(i);
    type2tc vector_type =
      to_vector_type(is_vector_type(op1->type) ? op1->type : op2->type).subtype;
    expr2tc local_op1 = op1;
    if (is_vector_type(op1->type))
    {
      local_op1 = index2tc(
        to_vector_type(op1->type).subtype,
        op1,
        constant_int2tc(get_uint32_type(), position));
    }

    expr2tc local_op2 = op2;
    if (op2 && is_vector_type(op2->type))
    {
      local_op2 = index2tc(
        to_vector_type(op2->type).subtype,
        op2,
        constant_int2tc(get_uint32_type(), position));
    }

    expr2tc to_add;
    switch (id)
    {
    case expr2t::neg_id:
      to_add = neg2tc(vector_type, local_op1);
      break;
    case expr2t::bitnot_id:
      to_add = bitnot2tc(vector_type, local_op1);
      break;
    case expr2t::sub_id:
      to_add = sub2tc(vector_type, local_op1, local_op2);
      break;
    case expr2t::mul_id:
      to_add = mul2tc(vector_type, local_op1, local_op2);
      break;
    case expr2t::div_id:
      to_add = div2tc(vector_type, local_op1, local_op2);
      break;
    case expr2t::modulus_id:
      to_add = modulus2tc(vector_type, local_op1, local_op2);
      break;
    case expr2t::add_id:
      to_add = add2tc(vector_type, local_op1, local_op2);
      break;
    case expr2t::shl_id:
      to_add = shl2tc(vector_type, local_op1, local_op2);
      break;
    case expr2t::bitxor_id:
      to_add = bitxor2tc(vector_type, local_op1, local_op2);
      break;
    case expr2t::bitor_id:
      to_add = bitor2tc(vector_type, local_op1, local_op2);
      break;
    case expr2t::bitand_id:
      to_add = bitand2tc(vector_type, local_op1, local_op2);
      break;
    case expr2t::ieee_add_id:
      to_add = ieee_add2tc(vector_type, local_op1, local_op2, rm);
      break;
    case expr2t::ieee_div_id:
      to_add = ieee_div2tc(vector_type, local_op1, local_op2, rm);
      break;
    case expr2t::ieee_sub_id:
      to_add = ieee_sub2tc(vector_type, local_op1, local_op2, rm);
      break;
    case expr2t::ieee_mul_id:
      to_add = ieee_mul2tc(vector_type, local_op1, local_op2, rm);
      break;
    default:
      assert(0 && "Unsupported operation for Vector");
      abort();
    }
    to_constant_vector2t(result).datatype_members[i] = to_add;
  }
  return result;
}

expr2tc make_cmp_value(const type2tc &t, int v)
{
  if (!is_struct_type(t))
    return expr2tc();
  const struct_type2t &st = to_struct_type(t);
  if (st.members.empty())
    return expr2tc();
  std::vector<expr2tc> ops;
  ops.reserve(st.members.size());
  ops.push_back(constant_int2tc(st.members[0], BigInt(v)));
  for (size_t i = 1; i < st.members.size(); ++i)
    ops.push_back(gen_zero(st.members[i]));
  return constant_struct2tc(t, std::move(ops));
}

void get_address_taken(
  const expr2tc &expr,
  std::unordered_set<irep_idt, irep_id_hash> &out)
{
  if (is_nil_expr(expr))
    return;
  if (is_address_of2t(expr))
  {
    const expr2tc root = root_symbol(to_address_of2t(expr).ptr_obj);
    if (!is_nil_expr(root))
      out.insert(to_symbol2t(root).thename);
  }
  expr->foreach_operand(
    [&out](const expr2tc &op) { get_address_taken(op, out); });
}

bool holds_pointer(const type2tc &type)
{
  if (is_pointer_type(type) || is_symbol_type(type))
    return true;
  if (is_array_type(type) || is_vector_type(type))
    return holds_pointer(array_or_vector_subtype(type));
  if (!is_struct_type(type) && !is_union_type(type))
    return false;
  const std::vector<type2tc> members = struct_union_members(type);
  return std::any_of(members.begin(), members.end(), holds_pointer);
}

expr2tc whole_object(expr2tc e)
{
  while (is_index2t(e) || is_member2t(e))
    e =
      is_index2t(e) ? to_index2t(e).source_value : to_member2t(e).source_value;
  return e;
}

expr2tc root_symbol(const expr2tc &e)
{
  expr2tc obj = e;
  while (is_member2t(obj) || is_index2t(obj) || is_typecast2t(obj))
    obj = is_member2t(obj)  ? to_member2t(obj).source_value
          : is_index2t(obj) ? to_index2t(obj).source_value
                            : to_typecast2t(obj).from;
  return is_symbol2t(obj) ? obj : expr2tc();
}

void get_symbols(
  const expr2tc &expr,
  std::unordered_set<expr2tc, irep2_hash> &symbols)
{
  if (is_nil_expr(expr))
    return;

  if (is_symbol2t(expr))
  {
    symbol2t s = to_symbol2t(expr);
    if (s.thename.as_string().contains("__ESBMC_"))
      return;
    symbols.insert(expr);
  }

  expr->foreach_operand(
    [&symbols](const expr2tc &e) -> void { get_symbols(e, symbols); });
}

// Overloads of the per-field operations in irep2_dispatch.h for field types
// that need non-default behaviour. The primary templates live there.

std::string indent_str_irep2(unsigned int indent)
{
  return std::string(indent, ' ');
}

template <>
void call_type_delegate<type2tc, type2t::subtype_delegate>(
  type2tc &ref,
  type2t::subtype_delegate &f)
{
  f(ref);
}

template <>
void call_type_delegate<std::vector<type2tc>, type2t::subtype_delegate>(
  std::vector<type2tc> &ref,
  type2t::subtype_delegate &f)
{
  for (type2tc &r : ref)
    f(r);
}

// ---------------------------------------------------------------------------
// type_to_string overloads
// ---------------------------------------------------------------------------

std::string type_to_string(const bool &thebool, int)
{
  return thebool ? "true" : "false";
}

std::string type_to_string(const sideeffect_allockind &data, int)
{
  switch (data)
  {
  case sideeffect_allockind::malloc:
    return "malloc";
  case sideeffect_allockind::realloc:
    return "realloc";
  case sideeffect_allockind::alloca:
    return "alloca";
  case sideeffect_allockind::cpp_new:
    return "cpp_new";
  case sideeffect_allockind::cpp_new_arr:
    return "cpp_new_arr";
  case sideeffect_allockind::nondet:
    return "nondet";
  case sideeffect_allockind::va_arg:
    return "va_arg";
  case sideeffect_allockind::printf2:
    return "printf2";
  case sideeffect_allockind::function_call:
    return "function_call";
  case sideeffect_allockind::preincrement:
    return "preincrement";
  case sideeffect_allockind::postincrement:
    return "postincrement";
  case sideeffect_allockind::predecrement:
    return "predecrement";
  case sideeffect_allockind::postdecrement:
    return "postdecrement";
  case sideeffect_allockind::old_snapshot:
    return "old_snapshot";
  case sideeffect_allockind::assigns_target:
    return "assigns_target";
  case sideeffect_allockind::statement_expression:
    return "statement_expression";
  case sideeffect_allockind::temporary_object:
    return "temporary_object";
  case sideeffect_allockind::gcc_conditional_expression:
    return "gcc_conditional_expression";
  case sideeffect_allockind::cpp_delete:
    return "cpp_delete";
  case sideeffect_allockind::cpp_delete_array:
    return "cpp_delete_array";
  }
  return "unknown";
}

std::string type_to_string(const unsigned int &theval, int)
{
  return std::to_string(theval);
}

std::string type_to_string(const constant_string_kindt &theval, int)
{
  switch (theval)
  {
  case constant_string_kindt::DEFAULT:
    return "default";
  case constant_string_kindt::WIDE:
    return "wide";
  case constant_string_kindt::UNICODE:
    return "unicode";
  }
  assert(0 && "Unrecognized constant_string_kindt enum value");
  abort();
}

std::string type_to_string(const pointer_ref_kindt &theval, int)
{
  switch (theval)
  {
  case pointer_ref_kindt::NONE:
    return "none";
  case pointer_ref_kindt::LVALUE:
    return "lvalue_reference";
  case pointer_ref_kindt::RVALUE:
    return "rvalue_reference";
  }
  assert(0 && "Unrecognized pointer_ref_kindt enum value");
  abort();
}

std::string type_to_string(const printf_kindt &theval, int)
{
  switch (theval)
  {
  case printf_kindt::PRINTF:
    return "printf";
  case printf_kindt::FPRINTF:
    return "fprintf";
  case printf_kindt::DPRINTF:
    return "dprintf";
  case printf_kindt::SPRINTF:
    return "sprintf";
  case printf_kindt::VFPRINTF:
    return "vfprintf";
  case printf_kindt::SNPRINTF:
    return "snprintf";
  case printf_kindt::VPRINTF:
    return "vprintf";
  case printf_kindt::VSPRINTF:
    return "vsprintf";
  case printf_kindt::VSNPRINTF:
    return "vsnprintf";
  case printf_kindt::ASPRINTF:
    return "asprintf";
  case printf_kindt::VASPRINTF:
    return "vasprintf";
  }
  assert(0 && "Unrecognized printf_kindt enum value");
  abort();
}

std::string type_to_string(const symbol_renaming_level &theval, int)
{
  switch (theval)
  {
  case symbol_renaming_level::level0:
    return "Level 0";
  case symbol_renaming_level::level1:
    return "Level 1";
  case symbol_renaming_level::level2:
    return "Level 2";
  case symbol_renaming_level::level1_global:
    return "Level 1 (global)";
  case symbol_renaming_level::level2_global:
    return "Level 2 (global)";
  }
  assert(0 && "Unrecognized renaming level enum");
  abort();
}

std::string type_to_string(const BigInt &theint, int)
{
  char buffer[256];
  char *buf;

  buf = theint.as_string(buffer, 256);
  return std::string(buf);
}

std::string type_to_string(const fixedbvt &theval, int)
{
  return theval.to_ansi_c_string();
}

std::string type_to_string(const ieee_floatt &theval, int)
{
  return theval.to_ansi_c_string();
}

template <typename T>
static std::string
container_vector_to_string(const std::vector<T> &theval, int indent)
{
  char buffer[64];
  std::string astring = "\n";
  int i;

  i = 0;
  for (auto const &it : theval)
  {
    snprintf(buffer, 63, "%d", i);
    buffer[63] = '\0';
    astring += indent_str_irep2(indent) + std::string(buffer) + ": " +
               it->pretty(indent + 2) + "\n";
    i++;
  }

  return astring;
}

std::string type_to_string(const std::vector<expr2tc> &theval, int indent)
{
  return container_vector_to_string(theval, indent);
}

std::string type_to_string(const std::vector<type2tc> &theval, int indent)
{
  return container_vector_to_string(theval, indent);
}

std::string type_to_string(const std::vector<irep_idt> &theval, int indent)
{
  char buffer[64];
  std::string astring = "\n";
  int i;

  i = 0;
  for (auto const &it : theval)
  {
    snprintf(buffer, 63, "%d", i);
    buffer[63] = '\0';
    astring += indent_str_irep2(indent) + std::string(buffer) + ": " +
               it.as_string() + "\n";
    i++;
  }

  return astring;
}

template <typename T>
static std::string container_to_string(const T &theval, int indent)
{
  if (theval.get() != nullptr)
    return theval->pretty(indent + 2);
  return "";
}

std::string type_to_string(const expr2tc &theval, int indent)
{
  return container_to_string(theval, indent);
}

std::string type_to_string(const type2tc &theval, int indent)
{
  return container_to_string(theval, indent);
}

std::string type_to_string(const irep_idt &theval, int)
{
  return theval.as_string();
}

// do_type_lt overloads. Trivial cases (bool, unsigned int, enums,
// fixedbvt, irep_idt, std::vector<irep_idt>) use the primary template
// in irep2_dispatch.h.

int do_type_lt(const BigInt &side1, const BigInt &side2)
{
  return side1.compare(side2);
}

template <typename T>
static int
container_vector_lt(const std::vector<T> &side1, const std::vector<T> &side2)
{
  if (side1.size() != side2.size())
    return side1.size() < side2.size() ? -1 : 1;

  auto it2 = side2.begin();
  for (auto const &it : side1)
  {
    if (int tmp = it->lt(**it2); tmp != 0)
      return tmp;
    ++it2;
  }
  return 0;
}

int do_type_lt(
  const std::vector<expr2tc> &side1,
  const std::vector<expr2tc> &side2)
{
  return container_vector_lt(side1, side2);
}

int do_type_lt(
  const std::vector<type2tc> &side1,
  const std::vector<type2tc> &side2)
{
  return container_vector_lt(side1, side2);
}

template <typename T>
static int container_lt(const T &side1, const T &side2)
{
  if (side1.get() == side2.get())
    return 0; // Catch nulls
  else if (side1.get() == nullptr)
    return -1;
  else if (side2.get() == nullptr)
    return 1;
  else
    return side1->lt(*side2.get());
}

int do_type_lt(const expr2tc &side1, const expr2tc &side2)
{
  return container_lt(side1, side2);
}

int do_type_lt(const type2tc &side1, const type2tc &side2)
{
  return container_lt(side1, side2);
}

std::vector<expr2tc>
pad_struct_operands(const struct_type2t &st, std::vector<expr2tc> ops)
{
  for (size_t i = 0; i < st.members.size(); i++)
    if (i <= ops.size() && is_padding_name(st.member_names[i].as_string()))
      ops.insert(ops.begin() + i, gen_zero(st.members[i]));
  return ops;
}

expr2tc shift_count(const expr2tc &value, const expr2tc &count)
{
  const type2tc &type = value->type;
  if (count->type->get_width() < type->get_width())
    return typecast2tc(type, count);
  const BigInt width(type->get_width());
  return if2tc(
    type,
    greaterthanequal2tc(count, constant_int2tc(count->type, width)),
    constant_int2tc(type, width),
    typecast2tc(type, count));
}

expr2tc strip_typecasts(const expr2tc &e)
{
  expr2tc r = e;
  while (is_typecast2t(r))
    r = to_typecast2t(r).from;
  return r;
}

irep_idt quantifier_bound_name(const expr2tc &binder)
{
  expr2tc sym = strip_typecasts(binder);
  if (is_address_of2t(sym))
    sym = to_address_of2t(sym).ptr_obj;
  return is_symbol2t(sym) ? to_symbol2t(sym).thename : irep_idt();
}

irep_idt quantifier_direct_bound_name(const expr2tc &binder)
{
  const expr2tc sym = strip_typecasts(binder);
  return is_address_of2t(sym) ? quantifier_bound_name(sym) : irep_idt();
}

/// A constant, or a bitvector symbol under casts.
static bool is_symbol_index(const expr2tc &e)
{
  const expr2tc *b = &e;
  while (is_typecast2t(*b))
    b = &to_typecast2t(*b).from;
  return is_constant_int2t(*b) || (is_symbol2t(*b) && is_bv_type(*b));
}

/// `&v`, `&v.m` or `&v[i]` for a symbol `v`, with `i` a constant or a
/// bitvector symbol.
static bool is_constant_address_of(const expr2tc &e)
{
  if (!is_address_of2t(e))
    return false;
  expr2tc obj = to_address_of2t(e).ptr_obj;
  while (!is_symbol2t(obj))
  {
    if (is_member2t(obj))
      obj = to_member2t(obj).source_value;
    else if (is_index2t(obj) && is_symbol_index(to_index2t(obj).index))
      obj = to_index2t(obj).source_value;
    else
      return false;
  }
  return true;
}

static bool is_address_table_element(const expr2tc &e)
{
  if (is_constant_int2t(e))
    return to_constant_int2t(e).value.is_zero();
  if (!is_unsignedbv_type(e))
    return false;
  if (is_add2t(e))
    return is_constant_int2t(to_add2t(e).side_2) &&
           is_typecast2t(to_add2t(e).side_1) &&
           is_address_table_element(to_add2t(e).side_1);
  if (is_sub2t(e))
    return is_constant_int2t(to_sub2t(e).side_2) &&
           is_typecast2t(to_sub2t(e).side_1) &&
           is_address_table_element(to_sub2t(e).side_1);
  if (!is_typecast2t(e))
    return false;
  const expr2tc &from = to_typecast2t(e).from;
  if (is_symbol2t(from))
    return is_bv_type(from);
  return is_constant_address_of(from);
}

/// The address element of @p element: itself, or member @p field of a struct
/// literal, nil for any other expression.
static expr2tc
table_element(const expr2tc &element, std::optional<unsigned> field)
{
  if (!field)
    return element;
  if (!is_constant_struct2t(element))
    return expr2tc();
  const auto &members = to_constant_struct2t(element).datatype_members;
  return *field < members.size() ? members[*field] : expr2tc();
}

bool is_address_table(const expr2tc &e, std::optional<unsigned> field)
{
  if (config.ansi_c.cheri != configt::ansi_ct::CHERI_OFF)
    return false;
  if (!is_array_type(e) || is_nil_expr(to_array_type(e->type).array_size))
    return false;
  const type2tc &subtype = to_array_type(e->type).subtype;
  if (
    field ? !is_struct_type(subtype)
          : subtype->get_width() != config.ansi_c.pointer_width())
    return false;
  const auto ok = [&field](const expr2tc &m) {
    const expr2tc el = table_element(m, field);
    return !is_nil_expr(el) &&
           el->type->get_width() == config.ansi_c.pointer_width() &&
           is_address_table_element(el);
  };
  if (is_constant_array2t(e))
  {
    const auto &members = to_constant_array2t(e).datatype_members;
    return std::all_of(members.begin(), members.end(), ok);
  }
  if (is_constant_array_of2t(e))
    return ok(to_constant_array_of2t(e).initializer);
  if (is_with2t(e))
    return ok(to_with2t(e).update_value) &&
           is_address_table(to_with2t(e).source_value, field);
  return false;
}

static expr2tc address_as_pointer(
  const type2tc &pointer_type,
  const expr2tc &table_member,
  std::optional<unsigned> field)
{
  const expr2tc element = table_element(table_member, field);
  if (is_constant_int2t(element))
    return gen_zero(pointer_type);
  if (!is_typecast2t(element))
    return typecast2tc(pointer_type, element);
  const expr2tc &address = to_typecast2t(element).from;
  if (is_symbol2t(address))
    return typecast2tc(pointer_type, element);
  return address->type == pointer_type ? address
                                       : typecast2tc(pointer_type, address);
}

expr2tc address_table_as_pointers(
  const type2tc &pointer_type,
  const expr2tc &table,
  std::optional<unsigned> field)
{
  if (!is_address_table(table, field))
    return expr2tc();
  const array_type2t &old_type = to_array_type(table->type);
  type2tc type =
    array_type2tc(pointer_type, old_type.array_size, old_type.size_is_infinite);

  if (is_constant_array2t(table))
  {
    std::vector<expr2tc> members;
    for (const expr2tc &m : to_constant_array2t(table).datatype_members)
      members.push_back(address_as_pointer(pointer_type, m, field));
    return constant_array2tc(type, members);
  }
  if (is_constant_array_of2t(table))
    return constant_array_of2tc(
      type,
      address_as_pointer(
        pointer_type, to_constant_array_of2t(table).initializer, field));

  const with2t &w = to_with2t(table);
  return with2tc(
    type,
    address_table_as_pointers(pointer_type, w.source_value, field),
    w.update_field,
    address_as_pointer(pointer_type, w.update_value, field));
}

const index2t *
address_table_index_read(const expr2tc &e, std::optional<unsigned> &field)
{
  const expr2tc *r = &e;
  if (is_member2t(e))
    r = &to_member2t(e).source_value;
  if (!is_index2t(*r) || !is_array_type(to_index2t(*r).source_value->type))
    return nullptr;
  if (is_member2t(e))
  {
    field = struct_union_get_component_number(
      to_array_type(to_index2t(*r).source_value->type).subtype,
      to_member2t(e).member);
    if (!field)
      return nullptr;
  }
  return &to_index2t(*r);
}

expr2tc
address_table_read_as_pointers(const type2tc &pointer_type, const expr2tc &e)
{
  std::optional<unsigned> field;
  const index2t *read = address_table_index_read(e, field);
  if (!read)
    return expr2tc();
  const expr2tc table =
    address_table_as_pointers(pointer_type, read->source_value, field);
  return is_nil_expr(table) ? table
                            : index2tc(pointer_type, table, read->index);
}
