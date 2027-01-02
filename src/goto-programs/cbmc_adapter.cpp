// Faithful C++ port of goto-transcoder's adapter.rs: rewrites CBMC irep
// conventions into ESBMC's so the result feeds symbolt::from_irep and the
// goto_program_irep convert() directly. Function/struct names and control flow
// mirror the Rust to keep the two implementations easy to diff.

#include <goto-programs/cbmc_adapter.h>
#include <goto-programs/goto_convert_class.h>
#include <util/config/config.h>
#include <util/irep/pad_names.h>
#include <util/lang/c_types.h>
#include <util/message/message.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace
{
constexpr std::string_view cbmc_pad_prefix = "$pad";

// Construct an id-only irep (mirrors Rust Irept::from(<string>)).
irept mk(const irep_idt &id)
{
  return irept(id);
}

// Mirrors Rust's `named_subt.contains_key`, honouring ESBMC's '#'-comment
// routing (all keys used here are non-'#', i.e. true named-subs).
bool has_sub(const irept &i, const irep_idt &k)
{
  // Mirror irept::is_comment: '#'-prefixed names live in the comments map.
  const std::string &ks = k.as_string();
  const irept::named_subt &m =
    (!ks.empty() && ks[0] == '#') ? i.get_comments() : i.get_named_sub();
  return m.contains(k);
}

// CBMC stores constant values (integer and floating-point alike) as hex;
// ESBMC wants a binary string whose length matches the constant's own type
// width. The Rust reference (`format!("{:032b}", ...)`) hardcoded 32, which
// truncated the representation of constants in wider (e.g. 64-bit) types: a
// 64-bit value was emitted as a <=33-char string and silently interpreted at
// 32 bits, so e.g. -5000000000LL verified as its low 32 bits (roadmap §4.3/§7).
// Pad to `width` bits instead.
std::string hex_to_bin(const std::string &hex, std::size_t width)
{
  std::string bits;
  if (hex.size() > 16)
  {
    // > 64 bits (e.g. a 128-bit float128 / long double constant): the value no
    // longer round-trips through uint64_t, so expand each hex digit to its four
    // bits directly. A non-hex character means the string is not hex after all
    // (already binary, or something unexpected) -- leave it unchanged.
    bits.reserve(hex.size() * 4);
    for (char ch : hex)
    {
      int v;
      if (ch >= '0' && ch <= '9')
        v = ch - '0';
      else if (ch >= 'a' && ch <= 'f')
        v = ch - 'a' + 10;
      else if (ch >= 'A' && ch <= 'F')
        v = ch - 'A' + 10;
      else
        return hex;
      for (int b = 3; b >= 0; --b)
        bits.push_back(static_cast<char>('0' + ((v >> b) & 1)));
    }
  }
  else
  {
    unsigned long long n = std::stoull(hex, nullptr, 16);
    if (n == 0)
      bits = "0";
    else
      while (n != 0)
      {
        bits.push_back(static_cast<char>('0' + (n & 1)));
        n >>= 1;
      }
    std::reverse(bits.begin(), bits.end());
  }
  if (bits.size() < width)
    bits = std::string(width - bits.size(), '0') + bits;
  return bits;
}

bool irep_contains(const irept &i, const irep_idt &id)
{
  if (i.id() == id)
    return true;
  for (const auto &s : i.get_sub())
    if (irep_contains(s, id))
      return true;
  for (const auto &p : i.get_named_sub())
    if (irep_contains(p.second, id))
      return true;
  for (const auto &p : i.get_comments())
    if (irep_contains(p.second, id))
      return true;
  return false;
}

// Width of a bitvector type irep; falls back to 32 if absent/malformed.
std::size_t bv_width(const irept &bv_type)
{
  const std::string ws = bv_type.find("width").id_string();
  if (!ws.empty() && ws.find_first_not_of("0123456789") == std::string::npos)
    return static_cast<std::size_t>(std::stoul(ws));
  return 32;
}

// Lowercase hex rendering of a small integer (no "0x").
std::string int_to_hex(unsigned long long value)
{
  if (value == 0)
    return "0";
  static const char *digits = "0123456789abcdef";
  std::string s;
  while (value != 0)
  {
    s.push_back(digits[value & 0xF]);
    value >>= 4;
  }
  std::reverse(s.begin(), s.end());
  return s;
}

// CPROVER's bare `string` type carries Java's @class_identifier. Every observed
// use is equality against, copy of, or assignment of a class-name *literal* --
// never concatenation, length or indexing (plan §4.1.1 measures both routes).
// So intern each distinct literal to a distinct integer and compare integers:
// faithful for equality, and no string-refinement backend is implied.
//
// Scoped deliberately to the bare `string` type. Java program strings are the
// java::java.lang.String struct, and CProver's string primitives are their own
// ids; both stay unhandled and decline gracefully rather than being interned
// into a silently wrong model.
constexpr unsigned CLASS_ID_WIDTH = 32;

// Interning must be injective program-wide, or two spellings of one class name
// compare unequal. fix_type/fix_expression run per symbol and per function, so
// the map is a function-local static rather than a parameter; persisting it
// across binaries in one process is correct for the same reason.
std::string intern_class_identifier(const std::string &literal)
{
  static std::unordered_map<std::string, unsigned> interned;
  return int_to_hex(interned.emplace(literal, interned.size()).first->second);
}

void intern_string_type(irept &candidate)
{
  if (candidate.id() == "string")
  {
    candidate.id("signedbv");
    candidate.set("width", CLASS_ID_WIDTH);
  }
}

// A "constant" irep of the given bitvector type holding the hex string `hex`,
// which fix_expression's own constant branch converts to a binary string of the
// type's exact width on the later recursion (the same path CBMC's own constants
// take -- see hex_to_bin), rather than duplicating that width logic here.
irept mk_bv_hex_const(const irept &bv_type, const std::string &hex)
{
  irept c("constant");
  c.add("type") = bv_type;
  c.add("value") = mk(hex);
  return c;
}

irept mk_bv_const(const irept &bv_type, unsigned long long value)
{
  return mk_bv_hex_const(bv_type, int_to_hex(value));
}

// Reads a raw CBMC integer constant. Values are hex strings at this point --
// fix_expression's own constant branch is what later rewrites them to binary of
// the type's width -- so parse base 16, and reject anything too wide for the
// conversion rather than letting stoull throw.
bool constant_uint(const irept &c, unsigned long long &out)
{
  if (c.id() != "constant")
    return false;

  const std::string v = c.find("value").id_string();
  if (
    v.empty() || v.size() > 16 ||
    v.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos)
    return false;

  out = std::stoull(v, nullptr, 16);
  return true;
}

// The value of `allocate`'s zero-init flag when it is a literal: a bool or
// integer constant, or the `k != 0` left by C's conversion of an integer
// literal to __CPROVER_bool.
bool constant_flag(const irept &flag, bool &value)
{
  const irep_idt &v = flag.find("value").id();
  if (flag.id() == "constant" && (v == "true" || v == "false"))
  {
    value = v == "true";
    return true;
  }

  unsigned long long lhs;
  unsigned long long rhs = 0;
  const bool ne = flag.id() == "notequal" && flag.get_sub().size() == 2;
  if (
    !constant_uint(ne ? flag.get_sub()[0] : flag, lhs) ||
    (ne && !constant_uint(flag.get_sub()[1], rhs)))
    return false;

  value = lhs != rhs;
  return true;
}

// A NULL-valued pointer constant migrates to the null symbol (migrate.cpp).
irept mk_null_ptr(const irept &ptr_type)
{
  irept c("constant");
  c.add("type") = ptr_type;
  c.add("value") = mk("NULL");
  return c;
}

// Hex of the `width`-bit mask that sets the low k bits of every 2k-bit block,
// built digit by digit so a width above 64 keeps its upper bits.
std::string swar_mask_hex(std::size_t width, std::size_t k)
{
  static const char *digits = "0123456789abcdef";
  std::string s;
  for (std::size_t nibble = 0; nibble * 4 < width; ++nibble)
  {
    unsigned d = 0;
    for (std::size_t b = 0; b < 4 && (nibble * 4) + b < width; ++b)
      if (((nibble * 4) + b) % (2 * k) < k)
        d |= 1u << b;
    s.push_back(digits[d]);
  }
  std::reverse(s.begin(), s.end());
  return s;
}

// A unary/binary expression node with raw operands in get_sub(); the later
// wrap step in fix_expression moves them into "operands" and the recursion
// normalises them, exactly as for CBMC's own nodes.
irept mk_unary(const irep_idt &id, const irept &type, const irept &op)
{
  irept e(id);
  e.add("type") = type;
  e.get_sub().push_back(op);
  return e;
}

irept mk_binary(
  const irep_idt &id,
  const irept &type,
  const irept &lhs,
  const irept &rhs)
{
  irept e(id);
  e.add("type") = type;
  e.get_sub().push_back(lhs);
  e.get_sub().push_back(rhs);
  return e;
}

// Rewrites `is_dynamic_object(p)` (__CPROVER_DYNAMIC_OBJECT) in place. A bare
// id irep can be a name: CBMC's contracts library has a local variable called
// is_dynamic_object.
void rewrite_is_dynamic_object(irept &irep)
{
  if (irep.id() != "is_dynamic_object" || irep.get_sub().size() != 1)
    return;

  // The body of __CPROVER_DYNAMIC_OBJECT in builtin_libs.c. The p != NULL
  // test is needed: a malloc that returns NULL marks object 0 dynamic.
  const irept ptr = irep.get_sub()[0];
  const typet bool_ty = bool_type();

  irept is_dynamic("symbol");
  is_dynamic.add("type") = array_typet(bool_ty, exprt("infinity", size_type()));
  is_dynamic.set("identifier", "c:@__ESBMC_is_dynamic");

  irep = mk_binary(
    "and",
    bool_ty,
    mk_binary("notequal", bool_ty, ptr, mk_null_ptr(ptr.find("type"))),
    mk_binary(
      "index",
      bool_ty,
      is_dynamic,
      mk_unary("pointer_object", pointer_type(), ptr)));
}

// Element type of a complex type irep, tolerant of both shapes: CBMC's raw
// form keeps it as the sole positional sub; the normalised form (fix_type /
// fix_expression's own type case) as the "subtype" named-sub.
irept complex_elem_type(const irept &ctype)
{
  if (has_sub(ctype, "subtype"))
    return ctype.find("subtype");
  if (!ctype.get_sub().empty())
    return ctype.get_sub()[0];
  return irept();
}

// Byte width of a Java array element. Java arrays hold only primitives and
// references, and every such type reaches the adapter carrying an explicit
// "width" -- c_bool[8], signedbv/unsignedbv[N], floatbv[N] and pointers alike
// (measured across the lowered corpus). Anything else has no width here and is
// declined by the caller rather than guessed at: bv_width's silent fall back to
// 32 would size an allocation wrongly, which is a false verdict rather than a
// crash.
bool element_bytes(const irept &elem_type, std::size_t &bytes)
{
  const std::string ws = elem_type.find("width").id_string();
  if (ws.empty() || ws.find_first_not_of("0123456789") != std::string::npos)
    return false;
  const std::size_t bits = static_cast<std::size_t>(std::stoul(ws));
  if (bits == 0 || bits % 8 != 0)
    return false;
  bytes = bits / 8;
  return true;
}

// CBMC lays out an array and a vector alike: the element type is the sole
// positional sub of the type, the elements those of the constant.
bool is_array_or_vector(const irep_idt &id)
{
  return id == "array" || id == "vector";
}

// ESBMC reads a statement's location from "#location"; CBMC keeps it, with the
// assertion's comment and property class, in "#source_location". An
// instruction's own location is carried separately.
void copy_code_location(irept &irep)
{
  if (irep.id() == "code" && has_sub(irep, "#source_location"))
    irep.add("#location") = irep.find("#source_location");
}

// A call's arguments, or a statement nested in an expression -- the block of a
// statement expression, which Kani builds vtables with -- whose operands CBMC
// keeps as positional subs. An instruction's own code is wrapped before this.
bool has_positional_operands(const irept &irep)
{
  return (irep.id() == "arguments" || irep.id() == "code") &&
         !irep.get_sub().empty();
}

// A member access on a complex value's "real"/"imag" component; "member" is
// in fix_expression's operand-wrap set.
irept complex_member(const irept &op, const char *name, const irept &elem)
{
  irept m("member");
  m.add("type") = elem;
  m.set("component_name", name);
  m.get_sub().push_back(op);
  return m;
}

void fix_expression(irept &irep)
{
  // CBMC's programs set the rounding mode through __CPROVER_rounding_mode, but
  // every float operation migrate builds reads ESBMC's own
  // c:@__ESBMC_rounding_mode (irep2_expr.h). Two different symbols meant the
  // write was inert: CBMC proves 1.0/3.0 differs between FE_DOWNWARD and
  // FE_UPWARD, ESBMC did not. Point the writes at the symbol the reads use.
  if (
    irep.id() == "symbol" &&
    irep.find("identifier").id() == "__CPROVER_rounding_mode")
    irep.set("identifier", "c:@__ESBMC_rounding_mode");

  if (
    irep.id() == "address_of" && !irep.get_sub().empty() &&
    irep.get_sub()[0].id() == "label")
  {
    // GNU labels-as-values: CBMC lowers a computed goto (`goto *p`) into a
    // concrete IF-chain that compares label addresses -- address_of(label) --
    // for equality; the addresses are only ever compared, never dereferenced.
    // ESBMC has no label-address node (its own frontend rejects indirect
    // gotos), so map each distinct label to a unique non-null (void *)K
    // constant: equality over those constants reproduces CBMC's control flow.
    // Same-named labels in different functions could collide, but comparing
    // their addresses across functions is undefined, so it cannot arise in a
    // valid program.
    static std::map<std::string, unsigned long long> label_addrs;
    const std::string label = irep.get_sub()[0].find("identifier").id_string();
    const unsigned long long addr =
      label_addrs.emplace(label, label_addrs.size() + 1).first->second;
    irept int_ty("unsignedbv");
    int_ty.set("width", config.ansi_c.pointer_width());
    irep = mk_unary("typecast", irep.find("type"), mk_bv_const(int_ty, addr));
    // Fall through: the operand-wrap step normalises the new typecast/constant.
  }

  rewrite_is_dynamic_object(irep);

  if (irep.id() == "count_leading_zeros" || irep.id() == "count_trailing_zeros")
  {
    // CBMC lowers __builtin_clz/__builtin_ctz to these expression ids, which
    // migrate_expr has no handler for (it aborts with "migrate expr failed").
    // ESBMC's native path resolves __builtin_clz at symex time
    // (run_builtin.cpp) via a popcount-based bit-count formula; there is no
    // clz/ctz irep2 node. Reproduce that formula here in terms of ids
    // migrate_expr already lowers (bitor, lshr, bitand, bitnot, "-", popcount),
    // so no new node is needed. Scoped to the CBMC --binary path, so it never
    // perturbs native handling (which never emits
    // count_{leading,trailing}_zeros as an expression). clz(0)/ctz(0) is UB;
    // bit_count_assertions claims the operand is non-zero when #bounds_check
    // is set.
    const bool leading = irep.id() == "count_leading_zeros";
    const irept operand = irep.get_sub().empty() ? irept() : irep.get_sub()[0];
    const irept optype = operand.find("type"); // operand's bitvector type
    const irept restype = irep.find("type");   // int result type (signedbv/32)
    const std::size_t width = bv_width(optype);

    if (leading)
    {
      // clz(x) = width - popcount(x with every bit below its most-significant
      // set bit smeared down), matching run_builtin.cpp exactly.
      irept smeared = operand;
      for (std::size_t shift = 1; shift < width; shift <<= 1)
        smeared = mk_binary(
          "bitor",
          optype,
          smeared,
          mk_binary("lshr", optype, smeared, mk_bv_const(optype, shift)));

      irept popcount("popcount");
      popcount.add("type") = restype;
      popcount.get_sub().push_back(smeared);

      irep.id("-");
      irep.get_sub().clear();
      irep.get_sub().push_back(mk_bv_const(restype, width));
      irep.get_sub().push_back(popcount);
    }
    else
    {
      // ctz(x) = popcount(~x & (x - 1)): the run of trailing-zero bit positions
      // (x-1 borrows through them, ~x keeps exactly those bits).
      irept arg = mk_binary(
        "bitand",
        optype,
        mk_unary("bitnot", optype, operand),
        mk_binary("-", optype, operand, mk_bv_const(optype, 1)));

      irep.id("popcount");
      irep.get_sub().clear();
      irep.get_sub().push_back(arg);
    }
  }

  if (irep.id() == "rol" || irep.id() == "ror")
  {
    // CBMC lowers __builtin_rotateleft{8,16,32,64}/__builtin_rotateright... to
    // rol/ror expression ids, which migrate_expr has no handler for (aborts
    // with "migrate expr failed"); ESBMC has no rotate irep2 node either. As
    // with clz/ctz above, reproduce the rotate from ids migrate_expr already
    // lowers (shl, lshr, bitor, bitand, "-"), so no new node is needed:
    //   rol(x, n) = (x << d) | (x >> (W - d)),  ror(x, n) = (x >> d) | (x << (W
    //   - d))
    // where d = n mod W. CBMC takes the distance mod the width (rol(x, W) == x,
    // rol(x, W + k) == rol(x, k)); W is always a power of two, so `& (W - 1)`
    // is the modulus. The complement (W - d) is also masked with (W - 1) so
    // that d == 0 yields a 0 shift rather than a full-width shift: rol(x, 0)
    // then reduces to (x << 0) | (x >> 0) == x. Scoped to the CBMC --binary
    // path.
    const bool left = irep.id() == "rol";
    const irept x = irep.get_sub().empty() ? irept() : irep.get_sub()[0];
    const irept n = irep.get_sub().size() > 1 ? irep.get_sub()[1] : irept();
    const irept optype = x.find("type"); // value's bitvector type
    const std::size_t width = bv_width(optype);

    // d = n & (W - 1); co = (W - d) & (W - 1)  (both in the value's width)
    const irept d =
      mk_binary("bitand", optype, n, mk_bv_const(optype, width - 1));
    const irept co = mk_binary(
      "bitand",
      optype,
      mk_binary("-", optype, mk_bv_const(optype, width), d),
      mk_bv_const(optype, width - 1));

    irept lo = mk_binary(left ? "shl" : "lshr", optype, x, d);
    irept hi = mk_binary(left ? "lshr" : "shl", optype, x, co);

    irep.id("bitor");
    irep.get_sub().clear();
    irep.get_sub().push_back(lo);
    irep.get_sub().push_back(hi);
  }

  if (irep.id() == "find_first_set")
  {
    // CBMC lowers __builtin_ffs/ffsl/ffsll to a find_first_set irep, which
    // migrate_expr has no handler for (it aborts with "migrate expr failed").
    // find_first_set(x) is the 1-based index of the least-significant set bit,
    // or 0 when x is zero -- exactly __builtin_ffs. ESBMC's native path does
    // not model ffs at all, so, as with clz/ctz above, reproduce it here in
    // terms of ids migrate_expr already lowers rather than adding an irep2
    // node:
    //   ffs(x) = (x == 0) ? 0 : popcount(~x & (x - 1)) + 1
    // The popcount term is exactly ctz(x) (see the count_trailing_zeros rewrite
    // above); the x == 0 guard is load-bearing because ~0 & (0 - 1) is
    // all-ones, whose popcount is the width, not 0. Scoped to the CBMC --binary
    // path, so it never perturbs native handling (which never emits
    // find_first_set).
    const irept operand = irep.get_sub().empty() ? irept() : irep.get_sub()[0];
    const irept optype = operand.find("type"); // operand's bitvector type
    const irept restype = irep.find("type");   // int result type (signedbv/32)

    // ctz(x) = popcount(~x & (x - 1)), reusing the trailing-zeros formula.
    irept ctz_arg = mk_binary(
      "bitand",
      optype,
      mk_unary("bitnot", optype, operand),
      mk_binary("-", optype, operand, mk_bv_const(optype, 1)));
    irept popcount("popcount");
    popcount.add("type") = restype;
    popcount.get_sub().push_back(ctz_arg);

    // ctz(x) + 1, then guard the zero input: (x == 0) ? 0 : ctz(x) + 1.
    irept ctz_plus1 =
      mk_binary("+", restype, popcount, mk_bv_const(restype, 1));
    irept bool_ty("bool");
    irept is_zero = mk_binary("=", bool_ty, operand, mk_bv_const(optype, 0));

    irep.id("if");
    irep.get_sub().clear();
    irep.get_sub().push_back(is_zero);
    irep.get_sub().push_back(mk_bv_const(restype, 0));
    irep.get_sub().push_back(ctz_plus1);
  }

  if (irep.id() == "bitreverse")
  {
    // CBMC lowers __builtin_bitreverse{8,16,32,64}, and Kani
    // u128::reverse_bits, to a bitreverse irep (reverse the bit order: bit i
    // <-> bit W-1-i), which migrate_expr has no handler for (aborts with
    // "migrate expr failed"); ESBMC has no bitreverse irep2 node. As with
    // clz/ctz above, reproduce it from ids migrate_expr already lowers (bitand,
    // shl, lshr, bitor) via the standard SWAR reversal: swap adjacent bits,
    // then 2-bit groups, then 4-bit, ... doubling the group size each step
    //   acc = ((acc & mask_k) << k) | ((acc >> k) & mask_k)
    // where mask_k selects the low k bits of every 2k-bit block. Scoped to the
    // CBMC --binary path, so it never perturbs native handling.
    const irept operand = irep.get_sub().empty() ? irept() : irep.get_sub()[0];
    const irept optype = operand.find("type"); // value's bitvector type
    const std::size_t width = bv_width(optype);

    irept acc = operand;
    for (std::size_t k = 1; k < width; k <<= 1)
    {
      const irept mask = mk_bv_hex_const(optype, swar_mask_hex(width, k));

      // acc = ((acc & mask) << k) | ((acc >> k) & mask)
      irept lo = mk_binary(
        "shl",
        optype,
        mk_binary("bitand", optype, acc, mask),
        mk_bv_const(optype, k));
      irept hi = mk_binary(
        "bitand",
        optype,
        mk_binary("lshr", optype, acc, mk_bv_const(optype, k)),
        mask);
      acc = mk_binary("bitor", optype, lo, hi);
    }

    irep = acc;
  }

  if (irep.id() == "sign" && irep.find("type").id() == "bool")
  {
    // CBMC's sign-bit predicate "sign" is bool-typed and used directly in
    // boolean contexts (e.g. the ternary condition in glibc's isinf). ESBMC's
    // equivalent irep, "signbit", is structurally fixed to int32 (1 iff the
    // sign bit is set), so it can't stand in for a bool. Rewrite sign(x) to
    // the boolean signbit(x) != 0 -- exactly the form ESBMC's own C frontend
    // produces for a sign-bit test in boolean context (clang_c_adjust_expr.cpp
    // __builtin_isinf_sign) -- so it type-checks where CBMC uses it. Scoped to
    // this CBMC path, so it never perturbs ESBMC's native signbit handling.
    irept operand;
    if (!irep.get_sub().empty())
      operand = irep.get_sub()[0];

    irept int_ty("signedbv");
    int_ty.set("width", "32");

    irept signbit("signbit");
    signbit.add("type") = int_ty;
    signbit.get_sub().push_back(operand);

    irept zero("constant");
    zero.add("type") = int_ty;
    zero.add("value") = mk(std::string(32, '0'));

    // Rebuild the node as notequal(signbit(x), 0); its bool type is retained.
    // The operand-wrap step below moves [signbit, zero] into "operands" and
    // the recursion normalises them (signbit's operand, the zero constant).
    irep.id("notequal");
    irep.get_sub().clear();
    irep.get_sub().push_back(signbit);
    irep.get_sub().push_back(zero);
  }

  if (
    (irep.id() == "forall" || irep.id() == "exists") &&
    irep.get_sub().size() == 2 && irep.get_sub()[0].id() == "tuple")
  {
    // CBMC binds a quantifier's variable(s) inside a "tuple" node in the first
    // operand; ESBMC's forall2t/exists2t (and the solver, smt_solver.cpp)
    // expect side_1 to be the bound symbol itself. Unwrap a single-symbol tuple
    // to the bare symbol. A tuple with more than one bound variable is left
    // untouched (forall2t binds exactly one symbol) so it aborts cleanly rather
    // than silently dropping the extra binders -- a soundness hazard.
    const irept &tuple = irep.get_sub()[0];
    if (tuple.get_sub().size() == 1)
    {
      // Copy the bound symbol out before overwriting the slot that holds the
      // tuple (the source lives inside it), mirroring fix_builtin_call's
      // copy-before-mutate discipline.
      const irept bound = tuple.get_sub()[0];
      irep.get_sub()[0] = bound;
    }
  }

  if (irep.id() == "complex" && has_sub(irep, "type"))
    // The complex *constructor* expression (real, imag operands) -- CBMC also
    // uses the id "complex" for the _Complex *type* itself, the same
    // type/expression ambiguity as "array" above; an expression always
    // carries a "type" named-sub, a type never does (types are normalised by
    // fix_type, which runs over the whole function irep afterwards). ESBMC's
    // own C frontend builds a complex value as a "struct" expr over the
    // complex type's (real, imag) components (clang_c_convert.cpp), and
    // constant_struct2t explicitly admits a complex-typed aggregate. "struct"
    // is in the operand-wrap set below.
    irep.id("struct");

  if (
    irep.id() == "typecast" && irep.find("type").id() == "complex" &&
    !irep.get_sub().empty())
  {
    // Casts *to* complex. There is no complex typecast in ESBMC's SMT layer;
    // its own C frontend lowers a real -> complex cast to a {value, 0}
    // aggregate and a complex -> complex cast to a component-wise cast
    // (clang_c_convert.cpp, CK_FloatingRealToComplex / CK_FloatingComplexCast).
    const irept elem = complex_elem_type(irep.find("type"));
    const irept op = irep.get_sub()[0];
    irept re;
    irept im;
    if (op.find("type").id() == "complex")
    {
      re = complex_member(op, "real", complex_elem_type(op.find("type")));
      im = complex_member(op, "imag", complex_elem_type(op.find("type")));
    }
    else
    {
      re = op;
      im = mk_bv_const(elem, 0);
    }
    if (!(re.find("type") == elem))
      re = mk_unary("typecast", elem, re);
    if (!(im.find("type") == elem))
      im = mk_unary("typecast", elem, im);
    irep.id("struct");
    irep.get_sub().clear();
    irep.get_sub().push_back(re);
    irep.get_sub().push_back(im);
  }
  else if (
    irep.id() == "typecast" && !irep.get_sub().empty() &&
    irep.get_sub()[0].find("type").id() == "complex")
  {
    // Casts *from* complex to a real type: C99 6.3.1.7 discards the imaginary
    // part, and ESBMC's own C frontend lowers this to a member access on the
    // real component (clang_c_convert.cpp, CK_FloatingComplexToReal). Without
    // this the raw typecast reaches the solver and aborts ("Typecast for
    // unexpected type"). The complex -> _Bool form does not arise: goto-cc
    // 6.8.0 itself crashes typechecking it, so no binary can contain one.
    const irept op = irep.get_sub()[0];
    const irept elem = complex_elem_type(op.find("type"));
    irept re = complex_member(op, "real", elem);
    if (irep.find("type") == elem)
      irep = re;
    else
      irep.get_sub()[0] = re;
  }

  if (
    (irep.id() == "+" || irep.id() == "-" || irep.id() == "*" ||
     irep.id() == "/") &&
    irep.find("type").id() == "complex" && irep.get_sub().size() >= 2)
  {
    // Complex arithmetic. There is no complex add/sub/mul/div in ESBMC's SMT
    // layer; its own C frontend lowers these component-wise over the (real,
    // imag) members at adjust time (clang_c_adjust_expr.cpp::
    // adjust_expr_binary_arithmetic). Mirror that lowering here.
    //
    // CBMC's +/* nodes can be n-ary (its simplifier may flatten a+b+c);
    // pre-fold to nested binaries, left-associatively, so the component-wise
    // lowering below only ever sees a pair. The nested node is complex-typed
    // and lands inside the member operands, where the later recursion lowers
    // it through this same case.
    while (irep.get_sub().size() > 2)
    {
      irept inner(irep.id());
      inner.add("type") = irep.find("type");
      inner.get_sub().push_back(irep.get_sub()[0]);
      inner.get_sub().push_back(irep.get_sub()[1]);
      irep.get_sub().erase(irep.get_sub().begin());
      irep.get_sub()[0] = inner;
    }
    const irept ctype = irep.find("type");
    const irept elem = complex_elem_type(ctype);

    // Promote a non-complex operand to {val, 0}, as the native frontend does.
    auto promote = [&](irept e) {
      if (e.find("type").id() == "complex")
        return e;
      irept s("struct");
      s.add("type") = ctype;
      s.get_sub().push_back(e);
      s.get_sub().push_back(mk_bv_const(elem, 0));
      return s;
    };
    const irept a = promote(irep.get_sub()[0]);
    const irept b = promote(irep.get_sub()[1]);

    // Component ops on a floatbv element must be the ieee_ forms, exactly as
    // the float-arithmetic promotion below rewrites scalar float ops.
    const bool fp = elem.id() == "floatbv";
    auto mk_op = [&](const char *id, const irept &lhs, const irept &rhs) {
      static const std::unordered_map<std::string, std::string> ieee = {
        {"+", "ieee_add"},
        {"-", "ieee_sub"},
        {"*", "ieee_mul"},
        {"/", "ieee_div"}};
      return mk_binary(fp ? ieee.at(id) : irep_idt(id), elem, lhs, rhs);
    };

    const irept ar = complex_member(a, "real", elem);
    const irept ai = complex_member(a, "imag", elem);
    const irept br = complex_member(b, "real", elem);
    const irept bi = complex_member(b, "imag", elem);
    irept new_real;
    irept new_imag;
    const std::string op = irep.id_string();
    if (op == "+" || op == "-")
    {
      new_real = mk_op(op.c_str(), ar, br);
      new_imag = mk_op(op.c_str(), ai, bi);
    }
    else if (op == "*")
    {
      new_real = mk_op("-", mk_op("*", ar, br), mk_op("*", ai, bi));
      new_imag = mk_op("+", mk_op("*", ar, bi), mk_op("*", ai, br));
    }
    else
    {
      const irept denom = mk_op("+", mk_op("*", br, br), mk_op("*", bi, bi));
      new_real =
        mk_op("/", mk_op("+", mk_op("*", ar, br), mk_op("*", ai, bi)), denom);
      new_imag =
        mk_op("/", mk_op("-", mk_op("*", ai, br), mk_op("*", ar, bi)), denom);
    }

    irep.id("struct");
    irep.get_sub().clear();
    irep.get_sub().push_back(new_real);
    irep.get_sub().push_back(new_imag);
  }

  if (
    irep.id() == "unary-" && irep.find("type").id() == "complex" &&
    !irep.get_sub().empty())
  {
    // Complex negation, component-wise like the binary arithmetic above.
    // (ESBMC's native frontend does not lower unary complex ops at all --
    // -z segfaults on the native path -- so the CBMC path gains coverage
    // native still lacks, as with ctz. GNU ~z conjugation is deliberately
    // NOT handled: CBMC 6.8.0 itself mis-models it, so there is no parity
    // target to match.)
    const irept elem = complex_elem_type(irep.find("type"));
    const irept op = irep.get_sub()[0];
    irep.id("struct");
    irep.get_sub().clear();
    irep.get_sub().push_back(
      mk_unary("unary-", elem, complex_member(op, "real", elem)));
    irep.get_sub().push_back(
      mk_unary("unary-", elem, complex_member(op, "imag", elem)));
  }

  if (irep.id() == "complex_real" || irep.id() == "complex_imag")
  {
    // __real__ / __imag__ accessors. ESBMC's own C frontend lowers these to a
    // member access on the complex value's (real, imag) components
    // (clang_c_convert.cpp, CK_FloatingComplexToReal / UO_Real); migrate_expr
    // has no complex_real/complex_imag handler. "member" is in the operand-wrap
    // set below.
    irep.set("component_name", irep.id() == "complex_real" ? "real" : "imag");
    irep.id("member");
  }

  if (irep.id() == "side_effect" && irep.find("statement").id() == "va_start")
  {
    // CBMC lowers va_start(ap, last) to a side_effect that points the va_list
    // at the last named parameter and then walks the stack for each va_arg
    // (which it lowers to a raw *(T *)ap dereference). ESBMC models variadic
    // arguments as discrete per-call symbols, not a contiguous stack, so that
    // pointer walk cannot recover them -- and migrate_expr abort()s on the
    // unrecognised statement. Decline cleanly (a throw the create_goto_program
    // handler turns into a graceful error exit, matching the malformed-input
    // recovery of roadmap §4.7) rather than crashing; correct <stdarg.h>
    // support on the --binary path needs a contiguous vararg layout and is
    // future work (roadmap §4.4).
    throw std::string(
      "CBMC adapter: variadic functions (va_start/va_arg) are not yet "
      "supported on the --binary path");
  }

  if (irep.id() == "side_effect" && irep.find("statement").id() == "allocate")
  {
    // CBMC's generic object allocation (remove_java_new.cpp:99-103): operands
    // are the byte size and a zero-initialise flag, and the type is already the
    // result pointer. Unlike malloc it never returns NULL, which CBMC's DFCC
    // contracts library relies on, so it calls the additions' helper that
    // assumes the allocation succeeds; lift_call_expressions hoists the call.
    const irept::subt ops = irep.get_sub();
    if (ops.size() != 2)
      throw std::string(
        "CBMC adapter: 'allocate' expects a size and a zero-init flag");
    bool zero;
    if (!constant_flag(ops[1], zero))
      throw std::string(
        "CBMC adapter: 'allocate' with a zero-init flag that is not a literal "
        "of at most 64 bits is not yet supported on the --binary path");

    irept size_arg(irep_idt("typecast"));
    size_arg.add("type") = static_cast<const irept &>(size_type());
    size_arg.get_sub().push_back(ops[0]);

    irept flag_arg(irep_idt("constant"));
    flag_arg.add("type") = mk("bool");
    flag_arg.set("value", zero ? "true" : "false");

    irept helper(irep_idt("symbol"));
    helper.set("identifier", "c:@F@__cbmc_allocate_impl");
    irept args(irep_idt("arguments"));
    args.get_sub().push_back(size_arg);
    args.get_sub().push_back(flag_arg);

    irep.id("sideeffect");
    irep.get_sub().clear();
    irep.add("statement") = mk("function_call");
    irep.get_sub().push_back(helper);
    irep.get_sub().push_back(args);
  }

  if (
    irep.id() == "side_effect" &&
    irep.find("statement").id() == "java_new_array_data")
  {
    // JBMC's lowering allocates an array payload with this side effect
    // (remove_java_new.cpp:239-251): its type is pointer-to-element and the
    // element *count* rides in the "size" named-sub, not an operand. ESBMC has
    // no counterpart, but the shape is exactly a malloc once the count is
    // scaled to bytes -- migrate_expr then maps it to allockind::malloc.
    const irept elem = complex_elem_type(irep.find("type"));
    std::size_t bytes = 0;
    if (!element_bytes(elem, bytes))
      throw std::string(
        "CBMC adapter: java_new_array_data element type has no usable width");

    const irept count = irep.find("size");
    const irept count_type = count.find("type");
    irept nbytes = count;
    if (bytes != 1)
    {
      nbytes = irept(irep_idt("*"));
      nbytes.add("type") = count_type;
      nbytes.get_sub().push_back(count);
      nbytes.get_sub().push_back(mk_bv_const(count_type, bytes));
    }

    irept size_arg(irep_idt("typecast"));
    size_arg.add("type") = static_cast<const irept &>(size_type());
    size_arg.get_sub().push_back(nbytes);
    // The paired ARRAY_SET needs this same extent, but as an *unfixed* copy:
    // it becomes a call argument that the normal pass will fix once, and
    // fixing twice re-wraps the operands into an empty list.
    const irept raw_size_arg = size_arg;
    // "#size" is a comment, which no later pass recurses into -- normalise it
    // here, as build_mem_rhs does for the same reason.
    fix_expression(size_arg);

    irep.id("sideeffect");
    irep.add("statement") = mk("malloc");
    // java_new_array_data is built with no operands (the count rides in the
    // "size" named-sub), but migrate_expr's allocation arm reads op0 -- an
    // operand-less sideeffect dereferences a null exprt there. Mirror
    // build_mem_rhs and carry the size as the operand too.
    irep.get_sub().clear();
    irep.get_sub().push_back(nbytes);
    irep.add("#size") = size_arg;
    // char, not the element type: "#size" is already a byte count, and comments
    // are not traversed by fix_type, so an element type left here would reach
    // migrate un-rewritten (a Java boolean[] payload arrives as c_bool, which
    // migrate has no case for).
    irep.add("#type") = static_cast<const irept &>(char_type());
    // Carries the byte extent to the paired ARRAY_SET two instructions later
    // (see instruction_to_esbmc_irep); the count is not derivable from the
    // type. A comment, so no later pass traverses or re-fixes it.
    irep.add("#java_array_payload") = raw_size_arg;
  }

  if (irep.id() == "side_effect")
    irep.id("sideeffect");
  else if (irep.id() == "string_constant")
    irep.id("string-constant");
  else if (irep.id() == "ieee_float_equal")
    irep.id("=");
  else if (irep.id() == "ieee_float_notequal")
    // CBMC's IEEE-754 float inequality (NaN != NaN is true) has no migrate_expr
    // handler, so it aborts with "migrate expr failed". ESBMC's own C frontend
    // lowers a float != to a plain "notequal" whose floatbv SMT encoding
    // already implements IEEE semantics (NaN-aware), so rewrite to that -- the
    // exact counterpart of the "ieee_float_equal" -> "=" rewrite above.
    // "notequal" is in the operand-wrap set below, so its operands reach
    // migrate_expr.
    irep.id("notequal");
  else if (
    (irep.id() == "+" || irep.id() == "-" || irep.id() == "*" ||
     irep.id() == "/") &&
    irep.find("type").id() == "floatbv")
  {
    // CBMC emits plain +/-/*// for float arithmetic, type-blind; ESBMC's own
    // C frontend promotes these to their ieee_ counterparts whenever the
    // type is floatbv (clang_c_adjust_expr.cpp::adjust_float_arith), and
    // downstream checks rely on that distinction (e.g. goto_check.cpp skips
    // the division-by-zero check for ieee_div, since it's defined IEEE-754
    // behaviour, not UB). Mirror that promotion here.
    if (irep.id() == "+")
      irep.id("ieee_add");
    else if (irep.id() == "-")
      irep.id("ieee_sub");
    else if (irep.id() == "*")
      irep.id("ieee_mul");
    else
      irep.id("ieee_div");
  }

  if (irep.id() == "constant")
  {
    // This pass runs before fix_type (see cbmc_to_esbmc_irep), so a class
    // identifier still carries its `string` type here -- the only signal
    // separating it from an ordinary integer constant. Intern the literal and
    // retype it, then let the hex path below encode it like any other integer.
    // Without this, bv_width finds no width on `string`, falls back to 32, and
    // hands the literal (or an empty value) to hex_to_bin as if it were hex.
    if (irep.find("type").id() == "string")
    {
      irep.add("value") =
        mk(intern_class_identifier(irep.find("value").id_string()));
      intern_string_type(irep.add("type"));
    }

    const std::string type_id = irep.find("type").id_string();
    if (type_id != "pointer" && type_id != "bool" && has_sub(irep, "value"))
    {
      const std::string val = irep.find("value").id_string();
      const std::size_t width = bv_width(irep.find("type"));
      // CBMC stores the value as hex; ESBMC wants a binary string of the type's
      // own bit width. A value already exactly `width` chars long is an
      // existing binary string (e.g. one this pass produced earlier) and is
      // left as-is; anything else is hex and gets converted (see hex_to_bin).
      // Keying on the type width, not a hardcoded 32, is what makes 128-bit
      // float128 / long double work: its value is 32 hex chars, which a `!= 32`
      // guard mistook for an already-binary 32-bit value and left as raw hex,
      // so migrate misdecoded it (1.5L read as ~0 -- a false verdict, not a
      // crash).
      if (val.size() != width)
        irep.add("value") = mk(hex_to_bin(val, width));
    }
  }

  static const std::unordered_set<std::string> expressions = {
    "if",
    "member",
    "typecast",
    "notequal",
    "and",
    "or",
    // Boolean implication (a ==> b); migrate_expr lowers "=>" to implies2t via
    // a wrapped operand pair. Common in quantifier bodies (__CPROVER_forall
    // guards) but valid in any boolean context.
    "=>",
    "mod",
    "not",
    "*",
    "/",
    "+",
    "-",
    "ieee_add",
    "ieee_sub",
    "ieee_mul",
    "ieee_div",
    "=",
    "<",
    "<=",
    ">",
    ">=",
    "unary-",
    "overflow_result-+",
    "overflow_result--",
    "overflow_result-*",
    "overflow_result-shr",
    // Overflow *predicates* (distinct from overflow_result, which returns the
    // value+flag pair): CBMC's `overflow-<op>` bool node, which __builtin_add/
    // sub/mul_overflow_p lower to. migrate_expr handles the whole family via
    // convert_operand_pair, so each just needs its operands wrapped (same
    // requirement as popcount/isnan); +/-/* are exercised by the builtins, the
    // rest share the identical mechanism.
    "overflow-+",
    "overflow--",
    "overflow-*",
    "overflow-/",
    "overflow-mod",
    "overflow-shl",
    "overflow-unary-",
    "lshr",
    "ashr",
    "shl",
    "address_of",
    "index",
    "byte_extract_little_endian",
    "byte_extract_big_endian",
    "byte_update_little_endian",
    "byte_update_big_endian",
    "pointer_object",
    "pointer_offset",
    "array_of",
    "sideeffect",
    "dereference",
    "object_size",
    "bitand",
    "bitor",
    "bitxor",
    "bitnot",
    "struct",
    "union",
    "return",
    "r_ok",
    "w_ok",
    "rw_ok",
    "isnan",
    "isinf",
    "isnormal",
    "isfinite",
    "nearbyint",
    "signbit",
    "ieee_sqrt",
    "ieee_fma",
    "abs",
    // Unary bit-builtins: migrate_expr already handles popcount/bswap via
    // op0(), but without wrapping CBMC's raw operands into "operands" here,
    // op0() reads an empty list (same failure shape as isnan/pointer_offset).
    // __builtin_bswap / __builtin_popcount lower to these ids in CBMC's goto.
    "popcount",
    "bswap",
    // Quantifier predicates: __CPROVER_forall/__CPROVER_exists lower to these
    // ids, which migrate_expr handles via op0()/op1() (bound symbol,
    // predicate). Without wrapping CBMC's raw operands into "operands" here,
    // op0() reads an empty operand list and segfaults (same failure shape as
    // isnan/popcount).
    "forall",
    "exists",
    // goto-cc removes the comma operator from code but keeps it in a loop
    // invariant.
    "comma",
    "unary+"};

  const std::string cur = irep.id_string();

  // In CBMC both an expression and a type can be named "array"; "array" is an
  // umbrella expression that can also mean index.
  const bool array_has_operand =
    is_array_or_vector(cur) && has_sub(irep, "type") &&
    irep.find("type").id() == cur && !irep.get_sub().empty();

  copy_code_location(irep);

  if (
    expressions.contains(cur) || array_has_operand ||
    has_positional_operands(irep))
  {
    irept operands;
    operands.get_sub() = irep.get_sub();
    irep.get_sub().clear();
    irep.add("operands") = operands;
  }

  for (auto &s : irep.get_sub())
    fix_expression(s);

  for (auto &p : irep.get_named_sub())
  {
    if (p.first == "components")
      for (auto &c : p.second.get_sub())
        c.id("component");
    fix_expression(p.second);
  }
}

// CBMC's anonymous-aggregate naming convention (roadmap §4.3).
bool is_anon_tag(const std::string &ident)
{
  return ident.size() >= 11 && ident.starts_with("tag-#anon#");
}

// A struct_tag/union_tag whose definition is not yet in the cache. CBMC emits
// an anonymous aggregate's type symbol *after* the struct that contains it (the
// aggregate tag encodes the container's layout), so the first fix pass reaches
// the container's anonymous member before that symbol is cached. Leave the tag
// unresolved -- exactly as fix_type already does for a not-yet-seen *named* tag
// -- so the re-check pass in adapt_cbmc_to_esbmc, which runs with the full
// cache, resolves it. Resolving from CBMC's own serialised type symbol (rather
// than parsing the tag-name grammar) guarantees the definition is
// byte-identical to the one the reader builds for the same member in an
// instruction, which with2t::assert_type_compat_for_with compares by value. A
// tag that is still unresolved after the re-check pass trips that pass's own
// "should have been resolved" guard.
void expand_anon_struct(const irept &)
{
}

// Decline CPROVER's symbolic `string` type, which reaches the adapter from
// every JBMC binary: the Java frontend types java.lang.Object's
// @class_identifier with it, and every Java class embeds java.lang.Object, so
// it surfaces during type migration before any instruction is examined. ESBMC
// has no string type -- migrate_type's fall-through logs a bare type dump,
// which is why the failure reads as the unhelpful "ERROR: string".
// Representing it means first deciding how class tags are modelled
// (docs/roadmap/jbmc-goto-binary-poc-plan.md §2.3.1 records the evidence), so
// decline rather than guess at a mapping.
//
// This must only fire in a *type* position. fix_type walks whole symbols and
// whole function bodies, so it also visits identifier nodes, whose id() is the
// identifier text itself -- and `string` is an ordinary C identifier. A bare
// string_typet serialises as {"id": "string"} with no subs, structurally
// indistinguishable from such a node, so position is the only usable signal.

// The named-sub keys under which a type -- and never an identifier -- appears.
// Everything else (name, identifier, base_name, ...) holds the identifier text
// as its id(), so descending one of those leaves type position.
bool is_type_edge(const irep_idt &key)
{
  return key == "type" || key == "subtype" || key == "return_type";
}

// `expanding` holds the tag identifiers whose definitions are currently being
// inlined on the recursion stack, so a recursive aggregate (e.g. a Rust struct
// holding a pointer to itself) can be detected and broken -- see the tag branch
// below. The two-argument overload seeds it for external callers.
// `in_type_position` records whether `self` was reached through a type edge.
// The rewrites below key on self.id(), which for an identifier node is the
// identifier text -- so without it, a C symbol named `c_bool`, `c_enum_tag` or
// `string` is mistaken for the type of the same name. That is not hypothetical:
// a function named c_bool had its name rewritten to `signedbv`, and the
// resulting binary verified to FAILED on a program that should pass.
void fix_type(
  irept &self,
  const std::unordered_map<std::string, irept> &cache,
  std::unordered_set<std::string> &expanding,
  bool in_type_position)
{
  if (in_type_position)
    intern_string_type(self);

  if (in_type_position && self.id() == "c_bool")
  {
    self.id("signedbv");
    return;
  }

  if (in_type_position && self.id() == "c_enum_tag")
  {
    // CBMC references an enum type via a c_enum_tag node -- the tag counterpart
    // of c_enum, mirroring struct_tag/union_tag. migrate_type maps c_enum/
    // incomplete_c_enum to a signed int (C99 6.7.2.2.3) but has no case for the
    // tag, so any enum-typed object aborts with "ERROR: c_enum_tag". An enum is
    // consistently int-typed and migrate discards the underlying width anyway,
    // so rather than resolve the tag through the cache (which only holds
    // struct/ union definitions) rewrite it to a bare c_enum and let migrate
    // yield the same int type.
    self = mk("c_enum");
    return;
  }

  if (self.id() == "c_bit_field")
  {
    // CBMC types a bitfield member as c_bit_field{width: N; sub[0]: <underlying
    // integer bv of width W>}. ESBMC has no c_bit_field type -- migrate_type
    // aborts on it ("ERROR: c_bit_field") -- and instead represents a bitfield
    // exactly as its native C frontend does (clang_c_convert.cpp::
    // get_bitfield_type): the underlying bv kind narrowed to the bitfield width
    // N, tagged #bitfield, carrying the underlying type as its subtype.
    // migrate_type then reads width N and yields an N-bit signedbv/unsignedbv.
    if (self.get_sub().empty())
    {
      // CBMC always emits the underlying integer type as sub[0]; a c_bit_field
      // without it is malformed. Fail loud (like expand_anon_struct) rather
      // than emit an id-less type migrate_type would choke on obscurely.
      log_error("CBMC adapter: c_bit_field without an underlying type");
      abort();
    }
    irept underlying = self.get_sub()[0];
    // A _Bool bitfield must not become signed: migrate reads a #bitfield bool
    // as an *unsigned* N-bit value, whereas fix_type maps CBMC's c_bool to
    // signedbv -- a 1-bit signedbv would read value 1 as -1. Detect the bool
    // underlying before that rewrite and base the bitfield on unsignedbv, as
    // get_bitfield_type does: spelling the id "bool" migrates to the same
    // unsignedbv[N] but makes gen_typecast_bool skip the boolean-context
    // coercion, leaving a non-bool operand in an &&/||/if (#6304).
    const bool bool_underlying =
      underlying.id() == "bool" || underlying.id() == "c_bool";
    fix_type(underlying, cache, expanding, true);
    const irep_idt bf_width = self.find("width").id();
    self.id(bool_underlying ? irep_idt("unsignedbv") : underlying.id());
    self.get_sub().clear();
    self.set("width", bf_width);
    self.set("#bitfield", true);
    self.add("subtype") = bool_underlying ? mk("bool") : underlying;
    return;
  }

  if (self.id() == "code" && has_sub(self, "parameters"))
  {
    irept arguments(irep_idt("arguments"));
    arguments.get_sub() = self.find("parameters").get_sub();
    self.add("arguments") = arguments;
  }

  if (has_sub(self, "components"))
  {
    irept &components = self.add("components");
    for (auto &v : components.get_sub())
    {
      v.id("component"); // fix_struct
      // A declared member may be named `$pad0` too; only the flag tells.
      const std::string name = v.get_string("name");
      if (v.get_bool("#is_padding") && has_prefix(name, cbmc_pad_prefix))
        v.set(
          "name",
          std::string(pad_prefix) + name.substr(cbmc_pad_prefix.size()));
    }
  }

  if (self.id() == "pointer")
  {
    // A struct/union tag under a pointer becomes a "symbol" back-reference
    // instead of being inlined -- the shape ESBMC's native frontends produce.
    // C recursion necessarily passes through a pointer (a struct cannot
    // contain itself by value), so this keeps every spelling of a recursive
    // type identical; inlining here left the symbol table with a
    // once-unrolled definition while instruction types were depth-1, and
    // comparisons between the two spellings either recursed without bound
    // (stack overflow in type2t::cmp) or reported a false "incompatible
    // base type". Anonymous tags cannot be recursive and ESBMC-side
    // resolution of their identifiers is unproven, so they keep the inline
    // path. Both pointee spellings must be handled: the raw positional sub,
    // and the already-moved "subtype" named-sub when a later pass re-fixes
    // with a fuller cache (mutually-recursive definitions resolve only then).
    irept *pointee = nullptr;
    if (has_sub(self, "subtype"))
      pointee = &self.add("subtype");
    else if (!self.get_sub().empty())
      pointee = self.get_sub().data();
    if (
      pointee &&
      (pointee->id() == "struct_tag" || pointee->id() == "union_tag") &&
      has_sub(*pointee, "identifier"))
    {
      const std::string ident = pointee->find("identifier").id_string();
      if (!is_anon_tag(ident) && cache.contains(ident))
      {
        irept ref = mk("symbol");
        ref.identifier(ident);
        *pointee = ref;
      }
    }
  }

  if (
    self.id() == "pointer" && !has_sub(self, "subtype") &&
    !self.get_sub().empty())
  {
    for (auto &v : self.get_sub())
      fix_type(v, cache, expanding, true);
    // The pointed-to type is the sole positional sub, exactly like the array
    // case below -- it must be assigned directly, not wrapped in an
    // intermediate group irep. typet::subtype() (util/type.h) is a direct
    // find("subtype"): wrapping here would make it return the wrapper
    // instead of the real type, silently downgrading every such pointer to
    // void* once migrate_type resolves it (irep2.h has no case for an
    // id-less group irep).
    irept magic = self.get_sub()[0];
    self.add("subtype") = magic;
    self.get_sub().clear();
  }

  if (
    is_array_or_vector(self.id()) && !has_sub(self, "subtype") &&
    !self.get_sub().empty())
  {
    irept magic = self.get_sub()[0];
    self.add("subtype") = magic;
    self.get_sub().clear();
    // CBMC can't decide whether array sizes are binary or hex.
    for (auto &p : self.get_named_sub())
      if (p.first == "size" && has_sub(p.second, "value"))
        fix_expression(p.second);
  }

  if (
    self.id() == "complex" && !has_sub(self, "type") &&
    !has_sub(self, "subtype") && !self.get_sub().empty())
  {
    // _Complex element type is the sole positional sub, exactly like pointer/
    // array above; migrate_type reads it via subtype() (a direct
    // find("subtype")). The !has_sub("type") conjunct keeps this from ever
    // eating a complex *constructor* expression (which fix_expression re-ids
    // to "struct" before fix_type runs -- but that ordering is not otherwise
    // enforced, and treating a constructor as a type would silently drop its
    // imaginary operand).
    irept magic = self.get_sub()[0];
    self.add("subtype") = magic;
    self.get_sub().clear();
  }

  // struct_tag and union_tag are the two aggregate references CBMC emits; both
  // resolve out of the same tag cache into their concrete definition.
  const bool is_tag = self.id() == "struct_tag" || self.id() == "union_tag";
  if (!is_tag)
  {
    for (auto &v : self.get_sub())
      fix_type(v, cache, expanding, in_type_position);
    for (auto &p : self.get_named_sub())
      fix_type(p.second, cache, expanding, is_type_edge(p.first));
    for (auto &p : self.get_comments())
      fix_type(p.second, cache, expanding, false);
    return;
  }

  if (!has_sub(self, "identifier"))
    return;

  const std::string ident = self.find("identifier").id_string();
  auto it = cache.find(ident);
  if (it == cache.end())
  {
    expand_anon_struct(self);
    return;
  }

  if (!expanding.insert(ident).second)
  {
    irept ref = mk("symbol");
    ref.identifier(ident);
    self = ref;
    return;
  }

  self = it->second;

  // The resolved aggregate may itself contain tags; redo the cache walk.
  if (irep_contains(self, "struct_tag") || irep_contains(self, "union_tag"))
  {
    for (auto &v : self.get_sub())
      fix_type(v, cache, expanding, in_type_position);
    for (auto &p : self.get_named_sub())
      fix_type(p.second, cache, expanding, is_type_edge(p.first));
    for (auto &p : self.get_comments())
      fix_type(p.second, cache, expanding, false);
  }

  expanding.erase(ident);
}

// External entry point: fresh expansion stack per top-level type.
void fix_type(irept &self, const std::unordered_map<std::string, irept> &cache)
{
  std::unordered_set<std::string> expanding;
  fix_type(self, cache, expanding, false);
}

// Entry point for a type SYMBOL's own definition: seed the expansion stack
// with the symbol's own tag identity so a self-reference (struct node { ...
// struct node *next; }) becomes a "symbol" back-reference immediately --
// the shape ESBMC's native frontends produce. Without the seed, the
// definition pass inlines the tag into itself once, and the symbol table
// ends up holding a once-unrolled definition while every other spelling of
// the type is depth-1: symbol-following type comparisons between the two
// spellings never align, and symex recurses without bound (stack-overflow
// segfault in type2t::cmp) the moment a pointer-typed member is read
// through a dereference (a.next->next on a linked list).
void fix_type_symbol_definition(
  irept &self,
  const std::unordered_map<std::string, irept> &cache,
  const std::string &self_ident)
{
  std::unordered_set<std::string> expanding{self_ident};
  fix_type(self, cache, expanding, false);
}

// Builds the malloc/alloca side_effect_exprt (irep shape) do_mem would have
// built, falling back to element type char -- do_mem's own fallback whenever
// the size argument isn't a recognisable sizeof(T) pattern, which a CBMC
// binary's argument never is (sizeof is constant-folded away by goto-cc
// well before the .goto file exists). A byte-granularity allocation is a
// sound, if less precise, model of any malloc(n)/alloca(n) call regardless of
// the pointer type it's later cast to. `statement` selects "malloc" (dynamic
// object) or "alloca" (automatic, freed on function return) -- migrate_expr
// maps them to sideeffect2t allockind malloc/alloca respectively.
irept build_mem_rhs(
  const irept &lhs,
  const irept::subt &args,
  const char *statement)
{
  if (args.size() != 1)
    return get_nil_irep();

  // get_alloc_size (goto-programs/builtin_functions.cpp) always coerces the
  // allocation size to size_t; mirror that instead of assuming CBMC's raw
  // argument already has the right width.
  irept size_arg(irep_idt("typecast"));
  size_arg.add("type") = static_cast<const irept &>(size_type());
  size_arg.get_sub().push_back(args[0]);
  // fix_expression only ever recurses into get_sub()/get_named_sub(), never
  // comments -- normalise (e.g. constant hex->binary) explicitly, since this
  // copy is about to be embedded in the "#size" comment, which no later pass
  // will otherwise reach.
  fix_expression(size_arg);

  irept sideeffect(irep_idt("sideeffect"));
  sideeffect.add("type") = lhs.find("type");
  sideeffect.add("statement") = mk(statement);
  sideeffect.get_sub().push_back(args[0]);
  sideeffect.add("#size") = size_arg;
  sideeffect.add("#type") = static_cast<const irept &>(char_type());
  return sideeffect;
}

// Builds a unary floating-point exprt (irep shape) with the given id, mirroring
// what clang_c_adjust_expr.cpp builds for a syntactically-recognised libm call
// (sqrt/sqrtf/sqrtl -> ieee_sqrt, nearbyint/nearbyintf/nearbyintl ->
// nearbyint). No explicit rounding_mode operand -- migrate_expr's ieee_sqrt /
// nearbyint handlers default to the standard c:@__ESBMC_rounding_mode symbol
// when one isn't present, same as the ieee_add/sub/mul/div family. That default
// symbol is defined by esbmc_parseoptions.cpp's synthesize_cprover_additions,
// which runs before read_cbmc_goto_object in every *normal* --binary
// invocation, but not under --no-cprover-additions -- currently masked there by
// an unrelated, pre-existing entry-point resolution gap, not a live bug today,
// but not this function's to assume away either.
irept build_unary_fp_rhs(
  const irept &lhs,
  const irept::subt &args,
  const char *id)
{
  if (args.size() != 1)
    return get_nil_irep();

  const irep_idt expr_id(id);
  irept result(expr_id);
  result.add("type") = lhs.find("type");
  result.get_sub().push_back(args[0]);
  return result;
}

// Builds the (ptr == NULL) ? malloc(size) : realloc(ptr) conditional
// goto_convertt::do_realloc produces for realloc(ptr, size). The null guard is
// load-bearing: symex_realloc assumes a live source object, so realloc(NULL, n)
// must route through the malloc side-effect (C says realloc(NULL, n) == malloc
// (n)). The malloc branch reuses build_mem_rhs; the realloc branch is a
// side_effect("realloc", ptr) carrying the byte size in "#size", which
// migrate_expr maps to sideeffect2t allockind realloc -> symex_realloc. The
// "if"/"="/sideeffect ids are all in fix_expression's wrap-set, so each node's
// operands are wrapped by the later recursion in instruction_to_esbmc_irep.
irept build_realloc_rhs(const irept &lhs, const irept::subt &args)
{
  if (args.size() != 2)
    return get_nil_irep();

  const irept ptr = args[0];
  const irept size = args[1];

  irept::subt size_only;
  size_only.push_back(size);
  irept malloc_branch = build_mem_rhs(lhs, size_only, "malloc");
  if (malloc_branch.is_nil())
    return get_nil_irep();

  // realloc branch: side_effect("realloc", ptr), #size = size coerced to size_t
  // (mirrors build_mem_rhs; get_alloc_size always coerces the allocation
  // size). fix_expression only recurses into get_sub()/get_named_sub(), never
  // comments, so normalise the "#size" copy explicitly here.
  irept size_arg(irep_idt("typecast"));
  size_arg.add("type") = static_cast<const irept &>(size_type());
  size_arg.get_sub().push_back(size);
  fix_expression(size_arg);

  irept realloc_branch(irep_idt("sideeffect"));
  realloc_branch.add("type") = lhs.find("type");
  realloc_branch.add("statement") = mk("realloc");
  realloc_branch.get_sub().push_back(ptr);
  realloc_branch.add("#size") = size_arg;

  irept is_null(irep_idt("="));
  is_null.add("type") = static_cast<const irept &>(bool_type());
  is_null.get_sub().push_back(ptr);
  is_null.get_sub().push_back(mk_null_ptr(ptr.find("type")));

  irept if_expr(irep_idt("if"));
  if_expr.add("type") = lhs.find("type");
  if_expr.get_sub().push_back(is_null);
  if_expr.get_sub().push_back(malloc_branch);
  if_expr.get_sub().push_back(realloc_branch);
  return if_expr;
}

// Builds an ieee_fma exprt for fma(a, b, c) = a*b + c (single-rounding fused
// multiply-add). migrate_expr reads op0/op1/op2 and defaults the rounding mode
// like the rest of the ieee_* family (see build_unary_fp_rhs).
irept build_fma_rhs(const irept &lhs, const irept::subt &args)
{
  if (args.size() != 3)
    return get_nil_irep();

  irept result(irep_idt("ieee_fma"));
  result.add("type") = lhs.find("type");
  for (const irept &a : args)
    result.get_sub().push_back(a);
  return result;
}

// __builtin_nan("")/__builtin_nanf("") construct a quiet NaN. CBMC's own
// <builtin-library-__builtin_nan> body returns floatbv_div(0, 0,
// rounding_mode), i.e. 0.0/0.0, so mirror that exactly: ieee_div of two +0.0
// constants of the result's float type. The NaN-payload string argument is
// ignored -- it does not affect NaN-ness, and ESBMC's own C frontend likewise
// folds __builtin_nan to a constant NaN without dereferencing it. ieee_div is
// in fix_expression's operand-wrap set and defaults its rounding mode like the
// rest of the ieee_* family. Restricted to double/float: CBMC 6.5.0 does not
// model __builtin_nanl as a NaN (its result compares equal to itself, so x != x
// is FALSE), so nanl is deliberately left as a bodyless external -- whose
// nondet return already yields the same FAILED verdict CBMC gives -- to
// preserve verdict parity.
irept build_nan_rhs(const irept &lhs)
{
  const irept ftype = lhs.find("type");
  irept zero(irep_idt("constant"));
  zero.add("type") = ftype;
  zero.add("value") = mk("0"); // hex 0 -> +0.0 after width-aware conversion
  irept result(irep_idt("ieee_div"));
  result.add("type") = ftype;
  result.get_sub().push_back(zero);
  result.get_sub().push_back(zero);
  return result;
}

// __builtin_huge_val{,f,l} / __builtin_inf{,f,l} construct positive infinity.
// CBMC's <builtin-library-*> bodies return it, but the bodies do not survive
// the reader/adapter (their flattened floatbv nodes have no migrate handler),
// so these reach symex as bodyless externals returning nondet -- and a valid
// `double x = __builtin_huge_val(); assert(x > 1e30)` reports a false FAILED.
// Emit +Inf directly as a floatbv constant: sign 0, exponent all ones, mantissa
// 0. The value is written as the full-width binary bit pattern
// (fix_expression's constant branch leaves an already-width-length string
// unchanged), which works for every width including 128-bit long double --
// unlike a 64-bit literal.
// (__builtin_inf -- double, no suffix -- is folded to a constant by CBMC and
// never reaches here; it is matched for uniformity and is harmless.)
irept build_inf_rhs(const irept &lhs)
{
  const irept ftype = lhs.find("type");
  const std::size_t width = bv_width(ftype);
  const std::string fs = ftype.find("f").id_string();
  const std::size_t frac =
    (!fs.empty() && fs.find_first_not_of("0123456789") == std::string::npos)
      ? static_cast<std::size_t>(std::stoul(fs))
      : 0;
  // width = 1 (sign) + exp_bits + frac, so exp_bits = width - 1 - frac.
  const std::size_t exp_bits = (width > frac + 1) ? width - 1 - frac : 0;

  // MSB-first: sign(0), exponent(all ones), fraction(zeros).
  std::string bits(width, '0');
  for (std::size_t i = 1; i <= exp_bits; ++i)
    bits[i] = '1';

  irept c(irep_idt("constant"));
  c.add("type") = ftype;
  c.add("value") = mk(bits);
  return c;
}

enum class builtin_rhs_kind
{
  mem,
  realloc,
  unary_fp,
  fma,
  nan,
  inf,
  zero,
};

struct builtin_rhs_rule
{
  builtin_rhs_kind kind;
  // The statement/expression id the builder takes, for the kinds that share a
  // builder across several spellings; unused otherwise.
  const char *id;
};

// The rhs a recognised value-returning builtin lowers to, or nil for a callee
// that is not one (roadmap §4.8) and for one whose arity does not match --
// fix_builtin_call declines both alike. The spellings are a table rather than
// an `||` chain so that adding a family costs a row, not a decision point: the
// twelve abs spellings alone put a chain over the complexity gate.
irept build_builtin_rhs(
  const std::string &callee,
  const irept &lhs,
  const irept::subt &args)
{
  // "abs" mirrors what clang_c_adjust_expr.cpp builds for a recognised
  // fabs/fabsf/fabsl call; migrate_expr's abs handler reads op0(), so "abs"
  // must be in fix_expression's operand-wrap set for the argument to reach it.
  // The native abs expr is type-agnostic (build_unary_fp_rhs takes the lhs
  // type), so the same rewrite covers the integer abs family -- CBMC emits
  // abs/labs/llabs/imaxabs (and their __builtin_ spellings) as bodyless
  // FUNCTION_CALL externals too, so without this ESBMC returns nondet and a
  // valid abs(-7)==7 reports FAILED where CBMC says SUCCESSFUL.
  //
  // setjmp: neither tool models the longjmp control transfer, so the direct
  // return is the only one the explored control flow can take and 0 is exact
  // -- the value CBMC itself assigns. Without this rule setjmp is a bodyless
  // external here, whose nondet return admits values the modelled program
  // cannot produce: a false FAILED on any setjmp-using binary. A longjmp still
  // fails to transfer control, exactly as under CBMC -- cbmc_setjmp_longjmp
  // pins that this rewrite does not claim otherwise.
  static const std::unordered_map<std::string, builtin_rhs_rule> rules = {
    {"malloc", {builtin_rhs_kind::mem, "malloc"}},
    {"alloca", {builtin_rhs_kind::mem, "alloca"}},
    {"__builtin_alloca", {builtin_rhs_kind::mem, "alloca"}},
    {"realloc", {builtin_rhs_kind::realloc, nullptr}},
    {"sqrtf", {builtin_rhs_kind::unary_fp, "ieee_sqrt"}},
    {"sqrt", {builtin_rhs_kind::unary_fp, "ieee_sqrt"}},
    {"sqrtl", {builtin_rhs_kind::unary_fp, "ieee_sqrt"}},
    {"nearbyint", {builtin_rhs_kind::unary_fp, "nearbyint"}},
    {"nearbyintf", {builtin_rhs_kind::unary_fp, "nearbyint"}},
    {"nearbyintl", {builtin_rhs_kind::unary_fp, "nearbyint"}},
    {"fma", {builtin_rhs_kind::fma, nullptr}},
    {"fmaf", {builtin_rhs_kind::fma, nullptr}},
    {"fmal", {builtin_rhs_kind::fma, nullptr}},
    {"__builtin_nan", {builtin_rhs_kind::nan, nullptr}},
    {"__builtin_nanf", {builtin_rhs_kind::nan, nullptr}},
    {"__builtin_huge_val", {builtin_rhs_kind::inf, nullptr}},
    {"__builtin_huge_valf", {builtin_rhs_kind::inf, nullptr}},
    {"__builtin_huge_vall", {builtin_rhs_kind::inf, nullptr}},
    {"__builtin_inf", {builtin_rhs_kind::inf, nullptr}},
    {"__builtin_inff", {builtin_rhs_kind::inf, nullptr}},
    {"__builtin_infl", {builtin_rhs_kind::inf, nullptr}},
    {"fabsf", {builtin_rhs_kind::unary_fp, "abs"}},
    {"fabs", {builtin_rhs_kind::unary_fp, "abs"}},
    {"fabsl", {builtin_rhs_kind::unary_fp, "abs"}},
    {"abs", {builtin_rhs_kind::unary_fp, "abs"}},
    {"labs", {builtin_rhs_kind::unary_fp, "abs"}},
    {"llabs", {builtin_rhs_kind::unary_fp, "abs"}},
    {"imaxabs", {builtin_rhs_kind::unary_fp, "abs"}},
    {"__builtin_abs", {builtin_rhs_kind::unary_fp, "abs"}},
    {"__builtin_labs", {builtin_rhs_kind::unary_fp, "abs"}},
    {"__builtin_llabs", {builtin_rhs_kind::unary_fp, "abs"}},
    {"__builtin_imaxabs", {builtin_rhs_kind::unary_fp, "abs"}},
    {"setjmp", {builtin_rhs_kind::zero, nullptr}},
    {"_setjmp", {builtin_rhs_kind::zero, nullptr}}};

  auto it = rules.find(callee);
  if (it == rules.end())
    return get_nil_irep();

  const builtin_rhs_rule &rule = it->second;
  switch (rule.kind)
  {
  case builtin_rhs_kind::mem:
    return build_mem_rhs(lhs, args, rule.id);
  case builtin_rhs_kind::realloc:
    return build_realloc_rhs(lhs, args);
  case builtin_rhs_kind::unary_fp:
    return build_unary_fp_rhs(lhs, args, rule.id);
  case builtin_rhs_kind::fma:
    return build_fma_rhs(lhs, args);
  case builtin_rhs_kind::nan:
    return build_nan_rhs(lhs);
  case builtin_rhs_kind::inf:
    return build_inf_rhs(lhs);
  case builtin_rhs_kind::zero:
    return mk_bv_const(lhs.find("type"), 0);
  }
  return get_nil_irep();
}

// CBMC-sourced FUNCTION_CALL instructions never go through ESBMC's own
// goto_convert, so ESBMC's builtin-call rewrites (e.g. malloc ->
// side_effect_exprt via goto-programs/builtin_functions.cpp, or sqrtf ->
// ieee_sqrt via clang-c-frontend/clang_c_adjust_expr.cpp) never fire for
// them; the call instead surfaces as a bodyless external function at symex
// time (roadmap §4.8). Recognise the small set of well-known builtins by
// callee name here instead, rewriting the FUNCTION_CALL's `code` into the
// ASSIGN shape the native pipeline would have produced. Returns true if
// `code` was rewritten (the caller must then also override the
// instruction's typeid to ASSIGN).
/// The additions bridge a CBMC `is_fresh` helper retargets to, or null.
///
/// CBMC re-links its contracts library at analysis time and serialises no body,
/// so ESBMC sees a bodyless external. The *assume*-side pair -- the enforce
/// direction assuming its requires, the replace direction assuming the callee's
/// ensures -- must allocate: the call is what writes a fresh object's address
/// through &p, and losing it leaves p unconstrained, turning a proof CBMC
/// completes into a false alarm on the first dereference (roadmap 4.6). The
/// *check*-side pair must not: satisfying "did the body really return something
/// fresh?" by allocating would mask the violation it exists to catch.
const char *is_fresh_bridge(const std::string &callee)
{
  if (
    callee == "__CPROVER_enforce_requires_is_fresh" ||
    callee == "__CPROVER_replace_ensures_is_fresh")
    return "c:@F@__cbmc_is_fresh_impl";

  if (
    callee == "__CPROVER_enforce_ensures_is_fresh" ||
    callee == "__CPROVER_replace_requires_is_fresh")
    return "c:@F@__cbmc_is_fresh_check_impl";

  return nullptr;
}

bool fix_builtin_call(irept &code)
{
  if (code.id() == "nil" || code.find("statement").id() != "function_call")
    return false;

  const irept::subt &sub = code.get_sub();
  if (sub.size() != 3 || sub[1].id() != "symbol")
    return false;

  const std::string callee = sub[1].find("identifier").id_string();

  // _FORTIFY_SOURCE (on by default in the macOS SDK) turns these into
  // __builtin___*_chk calls, which carry the destination's
  // __builtin_object_size as a trailing argument and have no body here. Drop
  // that argument: the copy's own bounds check already reports an overflow of
  // the destination object. A call of any other arity is left bodyless.
  static const std::unordered_map<std::string, std::pair<const char *, size_t>>
    fortified = {
      {"__builtin___memcpy_chk", {"c:@F@__ESBMC_memcpy", 4}},
      {"__builtin___memmove_chk", {"c:@F@__ESBMC_memmove", 4}},
      {"__builtin___memset_chk", {"c:@F@__ESBMC_memset", 4}},
      {"__builtin___strcpy_chk", {"c:@F@strcpy", 3}},
      {"__builtin___strncpy_chk", {"c:@F@strncpy", 4}},
      {"__builtin___strcat_chk", {"c:@F@strcat", 3}},
      {"__builtin___strncat_chk", {"c:@F@strncat", 4}}};
  auto chk_it = fortified.find(callee);
  if (
    chk_it != fortified.end() &&
    sub[2].get_sub().size() == chk_it->second.second)
  {
    code.get_sub()[1].set("identifier", chk_it->second.first);
    code.get_sub()[2].get_sub().pop_back();
    return false;
  }

  // memcpy/memset/memmove: CBMC inlines a <builtin-library-*> body that
  // performs the copy via ARRAY_COPY/ARRAY_REPLACE/ARRAY_SET
  // OTHER-instructions, which ESBMC's symex has no handler for and silently
  // skips -- so the copy never happens and a post-copy read of the destination
  // reports a false FAILED. memcmp is a bodyless external returning nondet, so
  // a valid comparison also reports a false FAILED. Rather than teach symex
  // those array ops, retarget the call to ESBMC's own well-tested memory
  // intrinsic: symex dispatches any c:@F@__ESBMC* call to run_intrinsic purely
  // by callee name (symex_main.cpp), so only the function symbol's identifier
  // needs to change -- the 3-argument signature (dst/src/n, s/c/n, s1/s2/n)
  // already matches intrinsic_memcpy/memset/memmove/memcmp, and the lhs may be
  // nil (the return value is often discarded). The instruction stays a
  // FUNCTION_CALL, so return false: the caller then keeps CBMC's original
  // FUNCTION_CALL instruction type rather than forcing it to ASSIGN.
  //
  // goto-instrument --dfcc passes the caller's write set as an extra last
  // argument, which the intrinsic does not check. A call that writes keeps
  // CBMC's body then, which checks each write against the set before its
  // ARRAY_* instruction (#12638); memcmp writes nothing, so it drops the set.
  // The second field is the most arguments a retargeted call may carry.
  static const std::unordered_map<std::string, std::pair<const char *, size_t>>
    mem_intrinsics = {
      {"memcpy", {"c:@F@__ESBMC_memcpy", 3}},
      {"memset", {"c:@F@__ESBMC_memset", 3}},
      {"memmove", {"c:@F@__ESBMC_memmove", 3}},
      {"memcmp", {"c:@F@__ESBMC_memcmp", 4}}};
  auto mem_it = mem_intrinsics.find(callee);
  const size_t nargs = sub[2].get_sub().size();
  if (mem_it != mem_intrinsics.end() && nargs <= mem_it->second.second)
  {
    code.get_sub()[1].set("identifier", mem_it->second.first);
    code.get_sub()[2].get_sub().resize(std::min<size_t>(nargs, 3));
    return false;
  }

  // CBMC's third argument is the memory map it threads through to state
  // separation between two is_fresh'd pointers; the bridge does not model that
  // yet, so it is dropped.
  if (
    const char *bridge = is_fresh_bridge(callee);
    bridge && sub[2].get_sub().size() == 3)
  {
    code.get_sub()[1].set("identifier", bridge);
    code.get_sub()[2].get_sub().resize(2);
    return false;
  }

  // Copy out of `code` before mutating it below -- sub/args (and anything
  // referencing into them) alias code.get_sub(), which code.get_sub().clear()
  // invalidates.
  const irept::subt args = sub[2].get_sub();

  // free(ptr) returns void, so unlike the value-returning builtins below it has
  // a nil lhs and lowers to an OTHER instruction carrying a "free" codet (the
  // shape goto_convertt::do_free produces), not an assign. migrate_expr maps
  // that to code_free2t -> symex_free, which actually deallocates and so lets
  // ESBMC detect use-after-free on CBMC binaries (otherwise free is a bodyless
  // external returning nondet and the deallocation is silently dropped).
  if (callee == "free")
  {
    if (args.size() != 1)
      return false;
    const irept ptr = args[0];
    code.set("statement", "free");
    code.get_sub().clear();
    code.get_sub().push_back(ptr);
    return true;
  }

  if (sub[0].is_nil())
    return false; // do_mem/the AST rewrite are themselves no-ops here

  const irept lhs = sub[0];

  const irept rhs = build_builtin_rhs(callee, lhs, args);
  if (rhs.is_nil())
    return false;

  code.set("statement", "assign");
  code.get_sub().clear();
  code.get_sub().push_back(lhs);
  code.get_sub().push_back(rhs);
  return true;
}

irept symbol_to_esbmc_irep(const cbmc_symbolt &sym)
{
  irept result;
  result.add("type") = sym.stype;
  result.add("symvalue") = sym.value;
  result.add("location") = sym.location;
  result.add("module") = mk(sym.module);
  result.add("mode") = mk(sym.mode);

  // fix_name is the identity in adapter.rs.
  if (sym.is_type)
    result.add("is_type") = mk("1");
  if (sym.is_macro)
    result.add("is_macro") = mk("1");
  if (sym.is_parameter)
    result.add("is_parameter") = mk("1");
  if (sym.is_lvalue)
    result.add("lvalue") = mk("1");
  if (sym.is_static_lifetime)
    result.add("static_lifetime") = mk("1");
  if (sym.is_file_local)
    result.add("file_local") = mk("1");
  // An initialised extern declaration is a definition (C11 6.9.2p1).
  if (sym.is_extern && sym.value.is_nil())
    result.add("is_extern") = mk("1");

  // thread_local translates directly: symbolt::is_thread_local is honoured by
  // symex (per-thread L1 renaming, renaming.cpp) and the race analysis
  // (rw_set.cpp). Only the static-lifetime case carries information -- CBMC
  // sets the bit on every stack-allocated symbol (locals, parameters, return
  // slots), which are per-frame in ESBMC by construction, so those are
  // dropped silently rather than warned about on every load.
  if (sym.is_thread_local && sym.is_static_lifetime)
    result.is_thread_local(true);

  // Flags ESBMC has no equivalent for are dropped (roadmap §4.5). Warn when
  // one is actually set: volatile at the symbol level is rare (CBMC keeps the
  // qualifier in the type, which migrates independently), weak matters only
  // if a later link step could override the definition, and property marks
  // CBMC-internal assertion bookkeeping.
  if (sym.is_volatile)
    log_warning("CBMC adapter: dropping 'volatile' on symbol {}", sym.name);
  if (sym.is_weak)
    log_warning("CBMC adapter: dropping 'weak' on symbol {}", sym.name);
  if (sym.is_property)
    log_warning("CBMC adapter: dropping 'property' on symbol {}", sym.name);

  result.add("base_name") = mk(sym.base_name);
  result.add("name") = mk(sym.name);

  fix_expression(result);
  return result;
}

// True if `v` writes all-zero bits: Java's primitive default and the null
// reference. Any other fill needs a per-element loop, so the caller declines.
bool is_zero_fill(const irept &v)
{
  if (v.id() != "constant")
    return false;
  const std::string val = v.find("value").id_string();
  if (val == "NULL")
    return true;
  return !val.empty() && val.find_first_not_of('0') == std::string::npos;
}

// `e` seen through its casts.
const irept &strip_typecasts(const irept &e)
{
  const irept *s = &e;
  while (s->id() == "typecast" && !s->get_sub().empty())
    s = &s->get_sub().front();
  return *s;
}

// True if `i` is a literal zero subscript, tolerating the width-coercing cast
// CBMC wraps an array index in.
bool is_zero_index(const irept &i)
{
  return is_zero_fill(strip_typecasts(i));
}

// Turns `code` into the call `callee(args...)`, discarding any result.
void make_call(irept &code, const char *callee, irept::subt args)
{
  irept func(irep_idt("symbol"));
  func.set("identifier", callee);

  irept arguments(irep_idt("arguments"));
  arguments.get_sub() = std::move(args);

  code.add("statement") = mk("function_call");
  code.get_sub() = {get_nil_irep(), func, arguments};
}

// Rewrites JBMC's `ARRAY_SET payload <0|NULL>` into a __ESBMC_memset call over
// the byte extent recorded when the payload was allocated two instructions
// earlier. __CPROVER_array_set carries no length of its own -- that is why the
// general case is still declined -- but the Java lowering always pairs it with
// a java_new_array_data whose element count we captured. Returns false (caller
// declines) if the pairing, the operand shape, or the all-zero fill does not
// hold, so an unrecognised array_set never silently becomes a no-op.
bool rewrite_java_array_set(
  irept &code,
  const std::unordered_map<std::string, irept> &payload_extent)
{
  const irept::subt ops = code.get_sub();
  if (ops.size() != 2 || !is_zero_fill(ops[1]))
    return false;

  auto it = payload_extent.find(ops[0].find("identifier").id_string());
  if (it == payload_extent.end())
    return false;

  make_call(
    code,
    "c:@F@__ESBMC_memset",
    {ops[0],
     mk_bv_const(static_cast<const irept &>(int_type()), 0),
     it->second});
  return true;
}

// The array a CBMC whole-object array codet (ARRAY_SET / ARRAY_COPY /
// ARRAY_REPLACE) operates on, or null when the operand does not name one
// statically. The pointer reaches the instruction as the decayed `&arr[0]`, so
// peel the casts, the address-of and that subscript. The result must be an
// array-typed *symbol*: CBMC works on the whole object the pointer lands in,
// which coincides with the array only when the array is the entire object. A
// member array (`&s.a[0]`) is therefore declined -- CBMC clobbers the rest of
// `s` too, so touching only `s.a` would claim SUCCESSFUL where CBMC reports a
// violation. A non-zero index would start from an offset, which a whole-array
// assignment cannot express, so only the decayed form is accepted.
const irept *whole_array_target(const irept &op)
{
  const irept *e = &strip_typecasts(op);
  if (e->id() != "address_of" || e->get_sub().empty())
    return nullptr;
  e = &e->get_sub().front();

  if (e->id() == "index")
  {
    if (e->get_sub().size() != 2 || !is_zero_index(e->get_sub()[1]))
      return nullptr;
    e = &e->get_sub().front();
  }

  return e->id() == "symbol" && e->find("type").id() == "array" ? e : nullptr;
}

// Rewrites `ARRAY_SET p v` (__CPROVER_array_set) into the fill assignment
// `ASSIGN arr := array_of(v)`.
// The instruction carries no length -- the extent is the pointee array's own,
// which is exactly what an array_of over that type expresses, so the recovered
// target supplies what the operand does not.
bool rewrite_array_set_fill(irept &code)
{
  const irept::subt ops = code.get_sub();
  if (ops.size() != 2)
    return false;

  const irept *target = whole_array_target(ops[0]);
  if (!target)
    return false;

  const irept &atype = target->find("type");
  if (atype.get_sub().empty())
    return false;

  // CBMC converts the fill to the element type -- `__CPROVER_array_set(d, 5)`
  // on a double[] leaves 5.0, and a char[] takes (char)300 -- so the value is
  // cast rather than reinterpreted. Without it a wider or differently-kinded
  // fill reaches the solver as an array_of whose operand sort disagrees with
  // the array's, which Bitwuzla rejects outright.
  irept value(irep_idt("typecast"));
  value.add("type") = atype.get_sub().front();
  value.get_sub().push_back(ops[1]);

  irept fill(irep_idt("array_of"));
  fill.add("type") = atype;
  fill.get_sub().push_back(value);

  code.add("statement") = mk("assign");
  code.get_sub().clear();
  code.get_sub().push_back(*target);
  code.get_sub().push_back(fill);
  return true;
}

// True if `op`, seen through its casts, points to one-byte integers.
bool points_to_bytes(const irept &op)
{
  const irept &type = strip_typecasts(op).find("type");
  const irept elem = complex_elem_type(type);
  std::size_t bytes = 0;
  return type.id() == "pointer" &&
         (elem.id() == "signedbv" || elem.id() == "unsignedbv") &&
         element_bytes(elem, bytes) && bytes == 1;
}

// Rewrites `ARRAY_SET p v` whose target is not a whole array, such as a heap
// buffer or an offset into an object, into a byte fill from p to the end of
// its object (synthesize_cprover_additions). CBMC fills elements of the
// object's own type, which a byte fill matches when the fill is zero or the
// object holds bytes; a byte pointer is taken as the latter, so a nonzero fill
// through a char * into a wider-typed object differs from CBMC and warns
// (cbmc_array_set_byte_pointer_typed, #11424).
bool rewrite_array_set_call(irept &code)
{
  const irept::subt ops = code.get_sub();
  if (
    ops.size() != 2 || ops[0].find("type").id() != "pointer" ||
    !(points_to_bytes(ops[0]) || is_zero_fill(ops[1])))
    return false;

  if (!is_zero_fill(ops[1]))
    log_warning(
      "CBMC adapter: __CPROVER_array_set through a byte pointer fills bytes; "
      "CBMC fills the elements of the object's own type, which differs for "
      "a nonzero fill into an array of wider elements");
  irept value(irep_idt("typecast"));
  value.add("type") = static_cast<const irept &>(unsigned_char_type());
  value.get_sub().push_back(ops[1]);
  make_call(code, "c:@F@__cbmc_array_set_impl", {ops[0], value});
  return true;
}

// Rewrites `ARRAY_COPY dst src` / `ARRAY_REPLACE dst src` into the whole-array
// `ASSIGN dst := src`, which both reduce to when the two arrays have the same
// type. They part company only when the extents differ, and neither remainder
// is a whole-array assignment: a longer `array_copy` destination is left
// *unconstrained* past the source extent (verified against CBMC), while
// `array_replace` overwrites only the prefix and preserves the tail. Those
// are left to rewrite_array_copy_call.
bool rewrite_array_copy(irept &code)
{
  const irept::subt ops = code.get_sub();
  if (ops.size() != 2)
    return false;

  const irept *dst = whole_array_target(ops[0]);
  const irept *src = whole_array_target(ops[1]);
  if (!dst || !src || !(dst->find("type") == src->find("type")))
    return false;

  code.add("statement") = mk("assign");
  code.get_sub().clear();
  code.get_sub().push_back(*dst);
  code.get_sub().push_back(*src);
  return true;
}

// Rewrites `ARRAY_COPY dst src` / `ARRAY_REPLACE dst src` whose operands are
// not two same-typed whole arrays -- heap buffers, offsets into an object,
// differing extents -- into a call to the boilerplate body that sizes both
// objects at run time (synthesize_cprover_additions).
bool rewrite_array_copy_call(irept &code, const irep_idt &stmt)
{
  const irept::subt &ops = code.get_sub();
  if (
    ops.size() != 2 || ops[0].find("type").id() != "pointer" ||
    ops[1].find("type").id() != "pointer")
    return false;

  make_call(
    code,
    stmt == "array_copy" ? "c:@F@__cbmc_array_copy_impl"
                         : "c:@F@__cbmc_array_replace_impl",
    ops);
  return true;
}

// Guards against building a pathological conjunction for a huge array; such a
// comparison is beyond BMC anyway, and declining beats exhausting memory.
const unsigned long long array_equal_max_elements = 4096;

// Rewrites `ARRAY_EQUAL lhs rhs result` (__CPROVER_array_equal) into
// `ASSIGN result := lhs[0] == rhs[0] && ... && lhs[n-1] == rhs[n-1]`. Unlike
// the rest of the family this codet carries its own destination -- the bool
// temporary CBMC declares for the call's value -- as a third operand, so the
// result lands there rather than on either array.
//
// The comparison is spelled out per element rather than as a whole-array `==`
// because ESBMC's array equality does not decide this: two arrays whose every
// in-bounds element is equal still compare may-differ (checked on both
// solvers, with and without initialisers), where CBMC -- which flattens arrays
// to fixed-size tuples -- answers equal. Indexing sidesteps that entirely.
//
// Arrays of differing type are declined: CBMC answers `false` for them (a
// shorter array is never equal to a longer one), but two spellings of one type
// would compare unequal as ireps while CBMC calls them equal, so a synthesised
// `false` risks a wrong verdict where a decline only costs a case.
bool rewrite_array_equal(irept &code)
{
  const irept::subt ops = code.get_sub();
  if (ops.size() != 3)
    return false;

  const irept *lhs = whole_array_target(ops[0]);
  const irept *rhs = whole_array_target(ops[1]);
  if (!lhs || !rhs || !(lhs->find("type") == rhs->find("type")))
    return false;

  const irept &atype = lhs->find("type");
  unsigned long long n = 0;
  if (
    atype.get_sub().empty() || !constant_uint(atype.find("size"), n) ||
    n == 0 || n > array_equal_max_elements)
    return false;

  const irept &elem = atype.get_sub().front();
  const irept &bool_ty = ops[2].find("type");
  const irept idx_ty = static_cast<const irept &>(int_type());

  irept result;
  for (unsigned long long i = 0; i < n; i++)
  {
    const irept subscript = mk_bv_const(idx_ty, i);
    irept eq = mk_binary(
      "=",
      bool_ty,
      mk_binary("index", elem, *lhs, subscript),
      mk_binary("index", elem, *rhs, subscript));
    result = i == 0 ? eq : mk_binary("and", bool_ty, result, eq);
  }

  code.add("statement") = mk("assign");
  code.get_sub().clear();
  code.get_sub().push_back(ops[2]);
  code.get_sub().push_back(result);
  return true;
}

// Rewrites `HAVOC_OBJECT p` (__CPROVER_havoc_object) into a call that havocs
// the whole of each object `p` may point into, whatever its offset, and claims
// nothing about it -- not even that it is live -- as CBMC's havoc_rec
// (symex_other.cpp).
bool rewrite_havoc_object(irept &code)
{
  if (code.get_sub().size() != 1)
    return false;

  make_call(code, "c:@F@__ESBMC_havoc_object_unchecked", code.get_sub());
  return true;
}

// DFCC (goto-instrument --dfcc) havocs each target of a write set with
// `*__havoc_target := nondet`. The program does not make that write, and the
// target may be a const object the contract lists but the code never writes,
// so it becomes __ESBMC_havoc_target, which symex runs without the read-only
// check (#11475). Returns 16 (FUNCTION_CALL) for that rewrite, else null.
const char *rewrite_contract_havoc(irept &code)
{
  if (code.get_sub().size() != 2)
    return nullptr;
  const irept &lhs = code.get_sub()[0];
  const irept &rhs = code.get_sub()[1];
  if (
    lhs.id() != "dereference" || lhs.get_sub().size() != 1 ||
    lhs.get_sub()[0].id() != "symbol" || rhs.id() != "side_effect" ||
    rhs.find("statement").id() != "nondet")
    return nullptr;
  const std::string &id = lhs.get_sub()[0].find("identifier").id_string();
  const size_t pos = id.rfind("::__havoc_target");
  if (pos == std::string::npos)
    return nullptr;
  const std::string suffix = id.substr(pos + 16);
  if (!suffix.empty() && suffix[0] != '$')
    return nullptr;
  make_call(code, "c:@F@__ESBMC_havoc_target", {lhs.get_sub()[0]});
  return "16";
}

// goto-cc lowers a call of a function named __CPROVER_uninterpreted_* to
// `lhs := function_application(f, tuple(args))`. Restores the call, which
// symex_uninterpreted_function models by name (#14393).
bool rewrite_uninterpreted_call(irept &code)
{
  if (code.get_sub().size() != 2)
    return false;
  const irept lhs = code.get_sub()[0];
  const irept application = code.get_sub()[1];
  const irept::subt &ops = application.get_sub();
  if (
    application.id() != "function_application" || ops.size() != 2 ||
    ops[0].id() != "symbol" || ops[1].id() != "tuple")
    return false;

  make_call(
    code, ops[0].find("identifier").id_string().c_str(), ops[1].get_sub());
  code.get_sub()[0] = lhs;
  return true;
}

// CBMC's whole-object codet statements are size-implicit: `array_set`
// (__CPROVER_array_set: set every element of the pointed-to array) and
// `array_equal` take the extent from the pointee's type, which nothing here
// reconstructs. Rewrite the shapes that need no extent and return the ESBMC
// instruction kind that rewrite implies (13 ASSIGN, 16 FUNCTION_CALL -- shared
// numbering, see map_cbmc_instruction_type), or null when `code` is not one of
// them. The rest are declined by throwing, which create_goto_program's handler
// turns into a graceful error exit (roadmap §4.7): migrate would otherwise
// abort() on them (SIGABRT). These reach the adapter from an explicit
// __CPROVER_array_set / _array_equal, and from CBMC's own memset body only
// when --dfcc gave the call a write set: fix_builtin_call retargets any other
// memset to __ESBMC_memset before its ARRAY_SET body runs (§4.8).
const char *rewrite_whole_object_codet(
  irept &code,
  const std::unordered_map<std::string, irept> &payload_extent)
{
  if (code.id() == "nil")
    return nullptr;

  const irep_idt stmt = code.find("statement").id();
  if (stmt == "array_set")
  {
    if (rewrite_java_array_set(code, payload_extent))
      return "16";
    if (rewrite_array_set_fill(code))
      return "13";
    if (rewrite_array_set_call(code))
      return "16";
  }
  else if (stmt == "array_copy" || stmt == "array_replace")
  {
    if (rewrite_array_copy(code))
      return "13";
    if (rewrite_array_copy_call(code, stmt))
      return "16";
  }
  else if (stmt == "array_equal")
  {
    if (rewrite_array_equal(code))
      return "13";
  }
  else if (stmt == "havoc_object")
  {
    if (rewrite_havoc_object(code))
      return "16";
  }
  else if (stmt == "assign")
    return rewrite_uninterpreted_call(code) ? "16"
                                            : rewrite_contract_havoc(code);
  else
    return nullptr;

  throw std::string(
    "CBMC adapter: '" + stmt.as_string() +
    "' whole-object operations are not yet supported on the --binary path");
}

// __CPROVER_loop_entry(e) and __CPROVER_old(e), which ESBMC cannot express.
bool uses_history_variable(const irept &i)
{
  if ((i.id() == "loop_entry" || i.id() == "old") && !i.get_sub().empty())
    return true;
  for (const auto &s : i.get_sub())
    if (uses_history_variable(s))
      return true;
  for (const auto &p : i.get_named_sub())
    if (uses_history_variable(p.second))
      return true;
  return false;
}

// __CPROVER_object_upto(ptr, size): the storage from ptr up to size bytes, how
// a Kani loop contract names a slice it may write.
bool is_object_upto(const irept &target)
{
  if (
    target.id() != "side_effect" ||
    target.find("statement").id() != "function_call" ||
    target.get_sub().size() != 2)
    return false;
  const irept &function = target.get_sub()[0];
  return function.id() == "symbol" &&
         function.get("identifier") == "__CPROVER_object_upto" &&
         target.get_sub()[1].get_sub().size() == 2;
}

// goto-cc and Kani keep a loop's invariant as a comment on its back edge's
// guard, which fix_expression does not visit. Only the loop-invariant modes
// read it, so leave it alone otherwise. Dropping an invariant is sound: the
// loop is then handled as if it had none.
void lift_loop_invariant(const irept &guard, irept &instruction)
{
  const irept &invariant = guard.find("#spec_loop_invariant");
  if (
    invariant.is_nil() ||
    !(config.options.get_bool_option("loop-invariant") ||
      config.options.get_bool_option("loop-invariant-check") ||
      config.options.get_bool_option("synthesise-loop-invariants")))
    return;

  if (uses_history_variable(invariant))
  {
    log_warning(
      "CBMC adapter: ignoring a loop invariant that uses "
      "__CPROVER_loop_entry or __CPROVER_old");
    return;
  }

  irept fixed = invariant;
  try
  {
    fix_expression(fixed);
  }
  catch (const std::string &e)
  {
    log_warning("CBMC adapter: ignoring a loop invariant: {}", e);
    return;
  }
  instruction.add("loop_invariant") = fixed;

  // A loop's assigns clause drives the frame rule and, under
  // --loop-declared-assigns, the havoc. A target ESBMC cannot express drops the
  // whole clause; a __CPROVER_object_upto range is expressible only for the
  // havoc.
  const irept &assigns = guard.find("#spec_assigns");
  const bool declared = config.options.get_bool_option("loop-declared-assigns");
  if (
    assigns.is_nil() ||
    !(declared || config.options.get_bool_option("loop-frame-rule")))
    return;

  irept targets;
  try
  {
    for (irept target : assigns.get_sub())
    {
      if (
        !is_lvalue(static_cast<const exprt &>(target)) &&
        !(declared && is_object_upto(target)))
      {
        log_warning(
          "CBMC adapter: ignoring a loop assigns clause: a target is not an "
          "lvalue");
        return;
      }
      fix_expression(target);
      targets.get_sub().push_back(target);
    }
  }
  catch (const std::string &e)
  {
    log_warning("CBMC adapter: ignoring a loop assigns clause: {}", e);
    return;
  }
  instruction.add("loop_assigns") = targets;
}

irept instruction_to_esbmc_irep(
  const cbmc_instructiont &ins,
  const std::map<unsigned, unsigned> &target_revmap,
  const std::string &function_name,
  std::unordered_map<std::string, irept> &payload_extent)
{
  irept result;

  // ESBMC expects code arguments inside "operands".
  irept code = ins.code;

  const char *whole_object_kind =
    rewrite_whole_object_codet(code, payload_extent);

  const bool rewrote_builtin_call = fix_builtin_call(code);
  irept operands;
  operands.get_sub() = code.get_sub();
  code.get_sub().clear();
  code.add("operands") = operands;

  if (
    (code.id() != "nil" && code.find("statement").id() == "assign") &&
    (code.find("operands").get_sub().size() != 2))
  {
    log_error("CBMC adapter: assign must have exactly two operands");
    abort();
  }

  result.add("code") = code;
  result.add("location") = ins.source_location;
  // fix_builtin_call rewrote a FUNCTION_CALL into an ASSIGN (malloc/sqrt/...)
  // or an OTHER "free" codet; the instruction kind must agree with the
  // rewritten code, not CBMC's original raw type. 13 is ASSIGN, 4 is OTHER
  // (shared numbering, see map_cbmc_instruction_type).
  // rewrite_whole_object_codet reports the kind its own rewrite implies.
  result.add("typeid") = mk(
    whole_object_kind ? whole_object_kind
    : rewrote_builtin_call
      ? (code.find("statement").id() == "free" ? "4" : "13")
      : std::to_string(map_cbmc_instruction_type(ins.instr_type)));
  result.add("guard") = ins.guard;

  if (!ins.targets.empty())
  {
    irept t_ireps;
    for (unsigned raw : ins.targets)
    {
      auto it = target_revmap.find(raw);
      if (it == target_revmap.end())
      {
        log_error("CBMC adapter: unresolved target number {}", raw);
        abort();
      }
      t_ireps.get_sub().push_back(mk(std::to_string(it->second)));
    }
    result.add("targets") = t_ireps;
  }

  if (!ins.labels.empty())
  {
    irept l_ireps;
    for (const auto &label : ins.labels)
      l_ireps.get_sub().push_back(mk(label));
    result.add("labels") = l_ireps;
  }

  result.add("function") = mk(function_name);

  fix_expression(result);
  lift_loop_invariant(ins.guard, result);

  // fix_expression is what turns java_new_array_data into a marked malloc, so
  // the extent is only visible now. Record it against the payload symbol for
  // the ARRAY_SET that follows.
  const irept &fixed = result.find("code");
  if (fixed.find("statement").id() == "assign")
  {
    const irept::subt &ops = fixed.find("operands").get_sub();
    if (ops.size() == 2 && has_sub(ops[1], "#java_array_payload"))
      payload_extent[ops[0].find("identifier").id_string()] =
        ops[1].find("#java_array_payload");
  }

  return result;
}

// __CPROVER_input/__CPROVER_output are trace-display annotations with no
// constraint semantics, and migrate_expr has no case for either. JBMC emits
// `input` for the entry point's arguments, so dropping only `output` left
// every Java main failing to migrate.
bool is_trace_io(const cbmc_instructiont &ins)
{
  const irep_idt stmt =
    ins.code.id() != "nil" ? ins.code.find("statement").id() : irep_idt();
  return stmt == "output" || stmt == "input";
}

// A condition the claim is evaluated under, or a quantifier whose bound
// variables it may use.
struct claim_scopet
{
  irept expr;
  bool binds;
};

bool is_checked_bit_count(const irept &e)
{
  return (e.id() == "count_leading_zeros" ||
          e.id() == "count_trailing_zeros") &&
         e.get_sub().size() == 1 && e.find("#bounds_check").id() == "1";
}

// The assertion that the operand of @p e is non-zero, under @p scopes from the
// outermost in.
cbmc_instructiont bit_count_assertion(
  const irept &e,
  const std::vector<claim_scopet> &scopes,
  const irept &location)
{
  const irept bool_ty("bool");
  const irept &operand = e.get_sub()[0];
  irept claim = mk_binary(
    "notequal", bool_ty, operand, mk_bv_const(operand.find("type"), 0));
  for (auto scope = scopes.rbegin(); scope != scopes.rend(); ++scope)
  {
    if (!scope->binds)
    {
      claim = mk_binary("=>", bool_ty, scope->expr, claim);
      continue;
    }
    irept forall = scope->expr;
    forall.id("forall");
    forall.get_sub()[1] = claim;
    claim = forall;
  }

  cbmc_instructiont assertion;
  assertion.instr_type = 3; // CBMC ASSERT
  assertion.code = get_nil_irep();
  assertion.guard = claim;
  assertion.source_location = location;
  // A check, not the user's assertion: it must survive --no-assertions.
  assertion.source_location.user_provided(false);
  const bool leading = e.id() == "count_leading_zeros";
  assertion.source_location.set(
    "comment",
    std::string("count ") + (leading ? "leading" : "trailing") +
      " zeros is undefined for value zero");
  assertion.source_location.set("property_class", "bit count");
  return assertion;
}

// CBMC's goto-check asserts that the operand of a count_leading/trailing_zeros
// marked #bounds_check is non-zero (goto_check_c.cpp, bounds_check_bit_count);
// the binary carries only the flag. As there, each claim is guarded by the
// && / || / ?: / ==> operands that decide whether the expression is evaluated,
// so `x ? clz(x) : 32` raises nothing, and is universally quantified over the
// variables of an enclosing forall/exists.
void collect_bit_count_claims(
  const irept &e,
  std::vector<claim_scopet> &scopes,
  const irept &location,
  std::vector<cbmc_instructiont> &asserts)
{
  const irep_idt &id = e.id();
  const irept::subt &ops = e.get_sub();
  const irept bool_ty("bool");

  if ((id == "forall" || id == "exists") && ops.size() == 2)
  {
    scopes.push_back({e, true});
    collect_bit_count_claims(ops[1], scopes, location, asserts);
    scopes.pop_back();
    return;
  }

  if (id == "if" && ops.size() == 3)
  {
    collect_bit_count_claims(ops[0], scopes, location, asserts);
    scopes.push_back({ops[0], false});
    collect_bit_count_claims(ops[1], scopes, location, asserts);
    scopes.back().expr = mk_unary("not", bool_ty, ops[0]);
    collect_bit_count_claims(ops[2], scopes, location, asserts);
    scopes.pop_back();
    return;
  }

  if (id == "and" || id == "or" || id == "=>")
  {
    const std::size_t depth = scopes.size();
    for (const irept &op : ops)
    {
      collect_bit_count_claims(op, scopes, location, asserts);
      scopes.push_back({id == "or" ? mk_unary("not", bool_ty, op) : op, false});
    }
    scopes.resize(depth);
    return;
  }

  for (const irept &op : ops)
    collect_bit_count_claims(op, scopes, location, asserts);

  if (is_checked_bit_count(e))
    asserts.push_back(bit_count_assertion(e, scopes, location));
}

std::vector<cbmc_instructiont>
bit_count_assertions(const cbmc_instructiont &ins)
{
  std::vector<cbmc_instructiont> asserts;
  std::vector<claim_scopet> scopes;
  collect_bit_count_claims(ins.code, scopes, ins.source_location, asserts);
  collect_bit_count_claims(ins.guard, scopes, ins.source_location, asserts);
  return asserts;
}

irept function_to_esbmc_irep(const cbmc_functiont &func)
{
  // CBMC numbers jump targets; ESBMC uses the position in the emitted program,
  // which the dropped trace-io instructions and the inserted bit-count
  // assertions both shift. A jump lands on the first assertion of its target.
  // config.options predates the --no-standard-checks expansion, so read both.
  const bool check_bit_count =
    !config.options.get_bool_option("no-bounds-check") &&
    !config.options.get_bool_option("no-standard-checks");
  std::vector<std::vector<cbmc_instructiont>> asserts(func.instructions.size());
  std::map<unsigned, unsigned> target_revmap;
  unsigned position = 0;
  for (std::size_t i = 0; i < func.instructions.size(); ++i)
  {
    const cbmc_instructiont &ins = func.instructions[i];
    target_revmap[ins.target_number] = position;
    if (is_trace_io(ins))
      continue;
    if (check_bit_count)
      asserts[i] = bit_count_assertions(ins);
    position += asserts[i].size() + 1;
  }

  irept result(irep_idt("goto-program"));
  // Byte extent per Java array payload symbol, populated at the allocation and
  // read by the ARRAY_SET that follows it. Function-local: JBMC emits the
  // allocate/assign/fill triple within a single function.
  std::unordered_map<std::string, irept> payload_extent;
  for (std::size_t i = 0; i < func.instructions.size(); ++i)
  {
    if (is_trace_io(func.instructions[i]))
      continue;
    for (const cbmc_instructiont &assertion : asserts[i])
      result.get_sub().push_back(instruction_to_esbmc_irep(
        assertion, target_revmap, func.name, payload_extent));
    result.get_sub().push_back(instruction_to_esbmc_irep(
      func.instructions[i], target_revmap, func.name, payload_extent));
  }
  return result;
}

} // namespace

unsigned map_cbmc_instruction_type(unsigned cbmc_type)
{
  // CBMC's goto_program_instruction_typet (CBMC
  // src/goto-programs/goto_program.h), named here so the CBMC->ESBMC mapping is
  // explicit and auditable. The numbering matches CBMC's enum exactly.
  enum cbmc_instruction_typet
  {
    CBMC_NO_INSTRUCTION_TYPE = 0,
    CBMC_GOTO = 1,
    CBMC_ASSUME = 2,
    CBMC_ASSERT = 3,
    CBMC_OTHER = 4,
    CBMC_SKIP = 5,
    CBMC_START_THREAD = 6,
    CBMC_END_THREAD = 7,
    CBMC_LOCATION = 8,
    CBMC_END_FUNCTION = 9,
    CBMC_ATOMIC_BEGIN = 10,
    CBMC_ATOMIC_END = 11,
    CBMC_RETURN = 12, // renamed SET_RETURN_VALUE upstream; value unchanged
    CBMC_ASSIGN = 13,
    CBMC_DECL = 14,
    CBMC_DEAD = 15,
    CBMC_FUNCTION_CALL = 16,
    CBMC_THROW = 17,
    CBMC_CATCH = 18,
    CBMC_INCOMPLETE_GOTO = 19,
  };

  switch (cbmc_type)
  {
  // ESBMC shares these enumerator values (goto_program.h), so the raw CBMC
  // value already names the right ESBMC kind: map by identity.
  case CBMC_NO_INSTRUCTION_TYPE:
  case CBMC_GOTO:
  case CBMC_ASSUME:
  case CBMC_ASSERT:
  case CBMC_OTHER:
  case CBMC_SKIP:
  case CBMC_LOCATION:
  case CBMC_END_FUNCTION:
  case CBMC_ATOMIC_BEGIN:
  case CBMC_ATOMIC_END:
  case CBMC_RETURN:
  case CBMC_ASSIGN:
  case CBMC_DECL:
  case CBMC_DEAD:
  case CBMC_FUNCTION_CALL:
  case CBMC_THROW:
  case CBMC_CATCH:
    return cbmc_type;

  case CBMC_START_THREAD:
  case CBMC_END_THREAD:
    log_error(
      "CBMC adapter: thread instruction ({}) is not supported; ESBMC models "
      "concurrency as intrinsic calls, not goto instruction types",
      cbmc_type == CBMC_START_THREAD ? "START_THREAD" : "END_THREAD");
    abort();

  case CBMC_INCOMPLETE_GOTO:
    log_error(
      "CBMC adapter: INCOMPLETE_GOTO (19) in a finished binary; the goto "
      "target was never resolved");
    abort();

  default:
    log_error("CBMC adapter: unknown CBMC instruction type {}", cbmc_type);
    abort();
  }
}

cbmc_adapted_resultt adapt_cbmc_to_esbmc(cbmc_parse_resultt parsed)
{
  cbmc_adapted_resultt out;
  out.symbols.reserve(parsed.symbols.size());
  out.functions.reserve(parsed.functions.size());

  // First, map all struct ref-types into concrete types via a tag cache.
  std::unordered_map<std::string, irept> type_cache;

  for (auto &sym : parsed.symbols)
  {
    if (
      sym.is_type && (sym.stype.id() == "struct" || sym.stype.id() == "union"))
    {
      // A struct_tag/union_tag reference identifies its definition by the type
      // symbol's *name*, which is scope-qualified: `tag-S` at file scope but
      // `main::1::tag-S` for a struct declared inside a function body. Keying
      // the cache by `"tag-" + base_name` only matched the former, so any
      // function-local struct went unresolved and aborted
      // ("struct_tag/union_tag should have been resolved"). Key by the symbol
      // name, which equals the reference identifier at every scope (identical
      // to the old key at file scope, where name == "tag-" + base_name). Seed
      // the expansion stack with the definition's own identity so
      // self-references stay "symbol" back-references (see
      // fix_type_symbol_definition).
      fix_type_symbol_definition(sym.stype, type_cache, sym.name);
      type_cache[sym.name] = sym.stype;
    }
    out.symbols.push_back(symbol_to_esbmc_irep(sym));
  }

  // A symbol might be defined later; re-check every symbol with the full cache.
  for (auto &symbol : out.symbols)
  {
    const bool is_type_symbol = has_sub(symbol, "is_type");
    if (is_type_symbol)
      fix_type_symbol_definition(
        symbol, type_cache, symbol.find("name").id_string());
    else
      fix_type(symbol, type_cache);
    if (
      irep_contains(symbol, "struct_tag") || irep_contains(symbol, "union_tag"))
    {
      log_error("CBMC adapter: struct_tag/union_tag should have been resolved");
      abort();
    }
    if (symbol.find("type").id() == "c_bool")
    {
      log_error("CBMC adapter: c_bool type should have been rewritten");
      abort();
    }
  }

  for (auto &func : parsed.functions)
  {
    irept function_irep = function_to_esbmc_irep(func);
    fix_type(function_irep, type_cache);
    out.functions.emplace_back(func.name, std::move(function_irep));
  }

  return out;
}
