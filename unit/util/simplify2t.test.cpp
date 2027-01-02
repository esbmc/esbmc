/*
 * SPDX-FileCopyrightText: 2025 Lucas Cordeiro, Jeremy Morse, Bernd Fischer,
 * Mikhail Ramalho
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <irep2/irep2.h>
#include <irep2/irep2_expr.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/arith/fixedbv.h>
#include <util/config/config.h>

namespace
{
struct config_init
{
  config_init()
  {
    config.ansi_c.address_width = 64;
  }
};
const config_init init;
} // namespace

TEST_CASE("Addition simplification: x + (-x) = 0", "[arithmetic][add]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc neg_x = neg2tc(get_int_type(32), x);
  const expr2tc expr = add2tc(get_int_type(32), x, neg_x);

  const expr2tc result = expr->simplify();

  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
}

TEST_CASE("Addition simplification: x + 0 = x", "[arithmetic][add]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));

  const expr2tc expr = add2tc(get_int_type(32), x, zero);

  const expr2tc result = expr->simplify();

  REQUIRE(!is_nil_expr(result));
  REQUIRE(result == x);
}

TEST_CASE("Addition constant folding: 5 + 3 = 8", "[arithmetic][add]")
{
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc add = add2tc(get_int_type(32), five, three);

  const expr2tc result = add->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 8);
}

TEST_CASE("Addition simplification: (base - X) + X = base", "[arithmetic][add]")
{
  const expr2tc base = symbol2tc(get_int_type(32), "base");
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc sub = sub2tc(get_int_type(32), base, x);

  const expr2tc add = add2tc(get_int_type(32), sub, x);

  const expr2tc result = add->simplify();

  REQUIRE(result == base);
}

TEST_CASE("Subtraction simplification: x - x = 0", "[arithmetic][sub]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");

  const expr2tc sub = sub2tc(get_int_type(32), x, x);

  const expr2tc result = sub->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
}

TEST_CASE(
  "Reassoc: nested mul under add still canonicalizes",
  "[arithmetic][reassoc]")
{
  // x + ((a * 2) * (b * 3)) — the outer add reassoc would treat the mul
  // subtree as opaque, but the simplifier must still let the mul chain
  // canonicalize into 6*a*b before the add sees it.
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc a = symbol2tc(get_int_type(32), "a");
  const expr2tc b = symbol2tc(get_int_type(32), "b");
  const expr2tc two = constant_int2tc(get_int_type(32), BigInt(2));
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc a2 = mul2tc(get_int_type(32), a, two);
  const expr2tc b3 = mul2tc(get_int_type(32), b, three);
  const expr2tc m = mul2tc(get_int_type(32), a2, b3);
  const expr2tc outer = add2tc(get_int_type(32), x, m);

  const expr2tc result = outer->simplify();

  // The result must collapse the 2*3 constant fold into a single 6.
  // The exact shape (associativity, operand order) is implementation-defined
  // but no path through the result should still contain both the literal 2
  // and the literal 3 — that would mean reassoc was suppressed.
  REQUIRE(!is_nil_expr(result));
  std::function<bool(const expr2tc &, const BigInt &)> contains_literal =
    [&](const expr2tc &e, const BigInt &lit) -> bool {
    if (is_constant_int2t(e) && to_constant_int2t(e).value == lit)
      return true;
    bool found = false;
    e->foreach_operand([&](const expr2tc &sub) {
      if (!is_nil_expr(sub) && contains_literal(sub, lit))
        found = true;
    });
    return found;
  };
  // After fold the mul subtree should have a 6, and lose either 2 or 3.
  REQUIRE(contains_literal(result, BigInt(6)));
  const bool both =
    contains_literal(result, BigInt(2)) && contains_literal(result, BigInt(3));
  REQUIRE_FALSE(both);
}

TEST_CASE(
  "Reassoc: (x & c1) & c2 folds constants",
  "[bitwise][reassoc][bitand]")
{
  // (x & 0xF0) & 0x0F  -> x & 0  -> 0
  const expr2tc x = symbol2tc(get_uint_type(32), "x");
  const expr2tc c1 = constant_int2tc(get_uint_type(32), BigInt(0xF0));
  const expr2tc c2 = constant_int2tc(get_uint_type(32), BigInt(0x0F));
  const expr2tc inner = bitand2tc(get_uint_type(32), x, c1);
  const expr2tc outer = bitand2tc(get_uint_type(32), inner, c2);

  const expr2tc result = outer->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
}

TEST_CASE("Reassoc: (x | c1) | c2 folds constants", "[bitwise][reassoc][bitor]")
{
  // (x | 0x01) | 0x02  -> x | 0x03
  const expr2tc x = symbol2tc(get_uint_type(32), "x");
  const expr2tc c1 = constant_int2tc(get_uint_type(32), BigInt(0x01));
  const expr2tc c2 = constant_int2tc(get_uint_type(32), BigInt(0x02));
  const expr2tc inner = bitor2tc(get_uint_type(32), x, c1);
  const expr2tc outer = bitor2tc(get_uint_type(32), inner, c2);

  const expr2tc result = outer->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_bitor2t(result));
  // The combined constant 0x03 must be present somewhere in the result.
  std::function<bool(const expr2tc &, const BigInt &)> has =
    [&](const expr2tc &e, const BigInt &lit) -> bool {
    if (is_constant_int2t(e) && to_constant_int2t(e).value == lit)
      return true;
    bool found = false;
    e->foreach_operand([&](const expr2tc &s) {
      if (!is_nil_expr(s) && has(s, lit))
        found = true;
    });
    return found;
  };
  REQUIRE(has(result, BigInt(0x03)));
}

TEST_CASE("Reassoc: (x ^ y) ^ x cancels to y", "[bitwise][reassoc][bitxor]")
{
  const expr2tc x = symbol2tc(get_uint_type(32), "x");
  const expr2tc y = symbol2tc(get_uint_type(32), "y");
  const expr2tc inner = bitxor2tc(get_uint_type(32), x, y);
  const expr2tc outer = bitxor2tc(get_uint_type(32), inner, x);

  const expr2tc result = outer->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(result == y);
}

TEST_CASE(
  "Vector mul: scalar zero fold preserves vector type",
  "[arithmetic][mul][vector]")
{
  // mul2t(vec_type, vec, scalar_zero) must NOT return the scalar zero — the
  // result type is vector, so the rewrite needs to broadcast or stay
  // structural. The simplifier's pre-vector scalar shortcuts now skip this
  // case and let distribute_vector_operation handle it.
  const type2tc i32 = get_int_type(32);
  const type2tc vec_type = vector_type2tc(i32, gen_ulong(4));
  std::vector<expr2tc> members{
    constant_int2tc(i32, BigInt(1)),
    constant_int2tc(i32, BigInt(2)),
    constant_int2tc(i32, BigInt(3)),
    constant_int2tc(i32, BigInt(4))};
  const expr2tc vec = constant_vector2tc(vec_type, std::move(members));
  const expr2tc zero = constant_int2tc(i32, BigInt(0));
  const expr2tc m = mul2tc(vec_type, vec, zero);

  const expr2tc result = m->simplify();

  // Either nil (no fold) or vector-typed. The key contract: the result
  // type must NOT be the scalar type of the zero operand.
  if (!is_nil_expr(result))
    REQUIRE(result->type == vec_type);
}

TEST_CASE(
  "Vector add of a constant and a symbolic vector adds lane by lane",
  "[arithmetic][add][vector]")
{
  // {1,2,3,4} + v distributes over the constant; each lane must add v's lane,
  // not the whole vector v, or the SMT layer sees a 32-bit plus a 128-bit add.
  const type2tc i32 = get_int_type(32);
  const type2tc vec_type = vector_type2tc(i32, gen_ulong(4));
  std::vector<expr2tc> members{
    constant_int2tc(i32, BigInt(1)),
    constant_int2tc(i32, BigInt(2)),
    constant_int2tc(i32, BigInt(3)),
    constant_int2tc(i32, BigInt(4))};
  const expr2tc vec = constant_vector2tc(vec_type, std::move(members));
  const expr2tc v = symbol2tc(vec_type, "v");

  const expr2tc result = add2tc(vec_type, vec, v)->simplify();

  REQUIRE(is_constant_vector2t(result));
  for (const expr2tc &lane : to_constant_vector2t(result).datatype_members)
  {
    REQUIRE(lane->type == i32);
    lane->foreach_operand(
      [&i32](const expr2tc &e) { REQUIRE(e->type == i32); });
  }
}

TEST_CASE(
  "Pointer-add fold: same-width sum widens to index_type2",
  "[arithmetic][add][pointer]")
{
  // (p + (s8)100) + (s8)100 — naive same-width fold would wrap to (s8)-56.
  // The simplifier sign-extends both offsets to index_type2 (signed long)
  // and emits the merged constant at that width, preserving the +200
  // semantic that pointer-arith expects after sign-extension.
  const type2tc ptr_type = pointer_type2tc(get_int_type(8));
  const expr2tc p = symbol2tc(ptr_type, "p");
  const expr2tc c1 = constant_int2tc(signedbv_type2tc(8), BigInt(100));
  const expr2tc c2 = constant_int2tc(signedbv_type2tc(8), BigInt(100));
  const expr2tc inner = add2tc(ptr_type, p, c1);
  const expr2tc outer = add2tc(ptr_type, inner, c2);

  const expr2tc result = outer->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_add2t(result));
  const add2t &a = to_add2t(result);
  const expr2tc &offset = is_constant_int2t(a.side_2) ? a.side_2 : a.side_1;
  REQUIRE(is_constant_int2t(offset));
  REQUIRE(to_constant_int2t(offset).value == BigInt(200));
  REQUIRE(offset->type == index_type2());
}

TEST_CASE(
  "Pointer-add fold: mixed-width offsets fold to index_type2",
  "[arithmetic][add][pointer]")
{
  // Inner offset signedbv 8 + outer signedbv 32. Both sign-extend to
  // index_type2 before the merge, so the rebuilt constant is 200 typed at
  // signed long — no information loss across the differing widths.
  const type2tc ptr_type = pointer_type2tc(get_int_type(8));
  const expr2tc p = symbol2tc(ptr_type, "p");
  const expr2tc c1 = constant_int2tc(signedbv_type2tc(8), BigInt(100));
  const expr2tc c2 = constant_int2tc(signedbv_type2tc(32), BigInt(100));
  const expr2tc inner = add2tc(ptr_type, p, c1);
  const expr2tc outer = add2tc(ptr_type, inner, c2);

  const expr2tc result = outer->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_add2t(result));
  const add2t &a = to_add2t(result);
  const expr2tc &offset = is_constant_int2t(a.side_2) ? a.side_2 : a.side_1;
  REQUIRE(is_constant_int2t(offset));
  REQUIRE(to_constant_int2t(offset).value == BigInt(200));
  REQUIRE(offset->type == index_type2());
}

TEST_CASE(
  "constant_array2t: uniform array does not fold to array_of",
  "[array][simplify]")
{
  // Folding a uniform finite constant_array to constant_array_of is unsound
  // under the SMT encoding: default_convert_array_of writes the initializer
  // at every domain index, including indices past the array's declared size,
  // so OOB reads return the initializer instead of being unconstrained.
  // Pin the contract by checking that constant_array2t::do_simplify leaves
  // a uniform finite array unchanged.
  const type2tc elem_type = get_int_type(32);
  const expr2tc zero = constant_int2tc(elem_type, BigInt(0));
  const expr2tc size = constant_int2tc(get_uint_type(32), BigInt(10));
  const type2tc arr_type = array_type2tc(elem_type, size, false);
  std::vector<expr2tc> members(10, zero);
  const expr2tc arr = constant_array2tc(arr_type, std::move(members));

  // do_simplify is the operator-local rewrite; it must NOT replace this
  // uniform constant_array with an array_of.
  const expr2tc result = arr->do_simplify();
  REQUIRE(is_nil_expr(result));
}

TEST_CASE(
  "Subtraction simplification: p - p uses ptrdiff result type",
  "[arithmetic][sub][pointer]")
{
  // Pointer subtraction has pointer operands but a ptrdiff/integer result
  // type. The self-sub rewrite must use the sub2t's own result type, not
  // the operand type, to avoid synthesizing a pointer-typed zero (NULL)
  // that downstream encoding can't handle.
  const type2tc ptr_type = pointer_type2tc(get_int_type(32));
  const type2tc result_type = signedbv_type2tc(64);
  const expr2tc p = symbol2tc(ptr_type, "p");
  const expr2tc sub = sub2tc(result_type, p, p);

  const expr2tc result = sub->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
  REQUIRE(result->type == result_type);
}

TEST_CASE("Subtraction simplification: x - 0 = x", "[arithmetic][sub]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc sub = sub2tc(get_int_type(32), x, zero);

  const expr2tc result = sub->simplify();
  REQUIRE(result == x);
}

TEST_CASE("Subtraction constant folding: 10 - 3 = 7", "[arithmetic][sub]")
{
  const expr2tc ten = constant_int2tc(get_int_type(32), BigInt(10));
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));

  const expr2tc sub = sub2tc(get_int_type(32), ten, three);

  const expr2tc result = sub->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 7);
}

TEST_CASE(
  "Subtraction simplification: (base + X) - X = base",
  "[arithmetic][sub]")
{
  const expr2tc base = symbol2tc(get_int_type(32), "base");
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc add = add2tc(get_int_type(32), base, x);

  const expr2tc expr = sub2tc(get_int_type(32), add, x);
  const expr2tc result = expr->simplify();

  REQUIRE(result == base);
}

TEST_CASE("Multiplication simplification: x * 0 = 0", "[arithmetic][mul]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc mul = mul2tc(get_int_type(32), x, zero);

  const expr2tc result = mul->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
}

TEST_CASE("Multiplication simplification: x * 1 = x", "[arithmetic][mul]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc one = constant_int2tc(get_int_type(32), BigInt(1));
  const expr2tc mul = mul2tc(get_int_type(32), x, one);

  const expr2tc result = mul->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Multiplication simplification: x * (-1) = -x", "[arithmetic][mul]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc minus_one = constant_int2tc(get_int_type(32), BigInt(-1));
  const expr2tc mul = mul2tc(get_int_type(32), x, minus_one);

  const expr2tc result = mul->simplify();

  REQUIRE(is_neg2t(result));
  REQUIRE(to_neg2t(result).value == x);
}

TEST_CASE("Multiplication constant folding: 4 * 5 = 20", "[arithmetic][mul]")
{
  const expr2tc four = constant_int2tc(get_int_type(32), BigInt(4));
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));

  const expr2tc mul = mul2tc(get_int_type(32), four, five);

  const expr2tc result = mul->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 20);
}

TEST_CASE(
  "Overflow shortcut: widened same-signed multiply folds to false",
  "[arithmetic][mul][overflow]")
{
  // (u32)a * (u32)b where a, b are u16: 16 + 16 <= 32, and the cast target
  // matches the overflow's own operand type, so overflow2t::do_simplify()
  // (#7840) must fold this without a solver query.
  const expr2tc from1 = symbol2tc(get_uint_type(16), "a");
  const expr2tc from2 = symbol2tc(get_uint_type(16), "b");
  const expr2tc side_1 = typecast2tc(get_uint_type(32), from1);
  const expr2tc side_2 = typecast2tc(get_uint_type(32), from2);
  const expr2tc mul = mul2tc(get_uint_type(32), side_1, side_2);
  const expr2tc overflow = overflow2tc(mul);

  const expr2tc result = overflow->do_simplify();

  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE(
  "Overflow shortcut: mul type mismatching its cast operands declines",
  "[arithmetic][mul][overflow]")
{
  // Same shape as above, but the mul's own declared type (signed int32) is
  // not the type its casts actually target (unsigned uint32) -- the pattern
  // migrate.cpp's mul2tc(op0->type, op0, op1) can produce for "overflow-*",
  // since assert_arith_2ops_consistency asserts only width, never
  // signedness. Reading from1/from2's signedness against operand->type here
  // would see two signed 16-bit sources and a signed 32-bit destination and
  // fold to false, even though the multiply the cast operands actually
  // compute is unsigned 32-bit, not signed. The type-match guard in
  // overflow2t::do_simplify() must decline instead.
  const expr2tc from1 = symbol2tc(get_int_type(16), "a");
  const expr2tc from2 = symbol2tc(get_int_type(16), "b");
  const expr2tc side_1 = typecast2tc(get_uint_type(32), from1);
  const expr2tc side_2 = typecast2tc(get_uint_type(32), from2);
  const expr2tc mul = mul2tc(get_int_type(32), side_1, side_2);
  const expr2tc overflow = overflow2tc(mul);

  const expr2tc result = overflow->do_simplify();

  REQUIRE(is_nil_expr(result));
}

TEST_CASE(
  "Overflow of constant operands folds to the exact range test",
  "[arithmetic][overflow]")
{
  const auto flag = [](const expr2tc &operand) {
    const expr2tc result = overflow2tc(operand)->do_simplify();
    REQUIRE(is_constant_bool2t(result));
    return to_constant_bool2t(result).value;
  };
  const auto u32 = [](uint64_t v) {
    return constant_int2tc(get_uint_type(32), BigInt(v));
  };
  const auto i8 = [](int v) {
    return constant_int2tc(get_int_type(8), BigInt(v));
  };

  // 65536 * 65536 needs 33 bits; 65535 * 65535 fits.
  REQUIRE(flag(mul2tc(get_uint_type(32), u32(65536), u32(65536))));
  REQUIRE(!flag(mul2tc(get_uint_type(32), u32(65535), u32(65535))));
  // An unsigned subtraction overflows when it would go below zero.
  REQUIRE(flag(sub2tc(get_uint_type(32), u32(5), u32(6))));
  REQUIRE(!flag(sub2tc(get_uint_type(32), u32(6), u32(6))));
  REQUIRE(flag(add2tc(get_uint_type(32), u32(0xffffffff), u32(1))));
  // Signed bounds: -128 - 1 and 127 + 1 leave i8, -128 * -1 too.
  REQUIRE(flag(sub2tc(get_int_type(8), i8(-128), i8(1))));
  REQUIRE(!flag(sub2tc(get_int_type(8), i8(-128), i8(0))));
  REQUIRE(flag(add2tc(get_int_type(8), i8(127), i8(1))));
  REQUIRE(flag(mul2tc(get_int_type(8), i8(-128), i8(-1))));
  REQUIRE(!flag(mul2tc(get_int_type(8), i8(-64), i8(2))));
}

TEST_CASE(
  "Overflow with a non-constant operand is not folded",
  "[arithmetic][overflow]")
{
  const expr2tc x = symbol2tc(get_uint_type(32), "x");
  const expr2tc two = constant_int2tc(get_uint_type(32), BigInt(2));
  REQUIRE(
    is_nil_expr(overflow2tc(mul2tc(get_uint_type(32), x, two))->do_simplify()));
}

TEST_CASE("Division simplification: x / 1 = x", "[arithmetic][div]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc one = constant_int2tc(get_int_type(32), BigInt(1));
  const expr2tc div = div2tc(get_int_type(32), x, one);

  const expr2tc result = div->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Division constant folding: 20 / 4 = 5", "[arithmetic][div]")
{
  const expr2tc twenty = constant_int2tc(get_int_type(32), BigInt(20));
  const expr2tc four = constant_int2tc(get_int_type(32), BigInt(4));
  const expr2tc div = div2tc(get_int_type(32), twenty, four);
  const expr2tc result = div->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 5);
}

TEST_CASE("Modulus simplification: x % x is not folded", "[arithmetic][mod]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc mod = modulus2tc(get_int_type(32), x, x);

  const expr2tc result = mod->simplify();

  REQUIRE(is_nil_expr(result));
}

TEST_CASE(
  "Equality simplification: (x * 3) == 0 -> x == 0 (odd c)",
  "[arithmetic][equal][mul]")
{
  // For odd c, modular bv multiplication is invertible, so (x * c) == 0
  // iff x == 0. Folding is sound.
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc mul = mul2tc(get_int_type(32), x, three);
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc eq = equality2tc(mul, zero);

  const expr2tc result = eq->simplify();

  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_equality2t(result));
  const equality2t &reduced = to_equality2t(result);
  REQUIRE(reduced.side_1 == x);
  REQUIRE(is_constant_int2t(reduced.side_2));
  REQUIRE(to_constant_int2t(reduced.side_2).value == 0);
}

TEST_CASE(
  "Equality simplification: (x * 2) == 0 is not folded (even c)",
  "[arithmetic][equal][mul]")
{
  // For even c, modular bv multiplication is NOT invertible. With c = 2 in
  // 8-bit unsigned, x = 128 satisfies (x * 2) == 0 mod 256 even though
  // x != 0. Folding (x * c) == 0 -> x == 0 would be unsound.
  const expr2tc x = symbol2tc(get_uint_type(8), "x");
  const expr2tc two = constant_int2tc(get_uint_type(8), BigInt(2));
  const expr2tc mul = mul2tc(get_uint_type(8), x, two);
  const expr2tc zero = constant_int2tc(get_uint_type(8), BigInt(0));
  const expr2tc eq = equality2tc(mul, zero);

  const expr2tc result = eq->simplify();

  // Either nil (no rewrite) or unchanged equality structure with the mul
  // intact — the key property is that we do NOT collapse to (x == 0).
  if (!is_nil_expr(result))
  {
    REQUIRE(is_equality2t(result));
    const equality2t &reduced = to_equality2t(result);
    // The mul side must still be a mul (not the bare symbol x).
    REQUIRE_FALSE(reduced.side_1 == x);
    REQUIRE_FALSE(reduced.side_2 == x);
  }
}

TEST_CASE("Modulus simplification: x % 1 = 0", "[arithmetic][mod]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc one = constant_int2tc(get_int_type(32), BigInt(1));
  const expr2tc expr = modulus2tc(get_int_type(32), x, one);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
}

TEST_CASE("Modulus constant folding: 17 % 5 = 2", "[arithmetic][mod]")
{
  const expr2tc seventeen = constant_int2tc(get_int_type(32), BigInt(17));
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc expr = modulus2tc(get_int_type(32), seventeen, five);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 2);
}

TEST_CASE("Logical NOT simplification: !(!x) = x", "[logical][not]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc not_x = not2tc(x);
  const expr2tc expr = not2tc(not_x);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Logical NOT constant folding: !true = false", "[logical][not]")
{
  const expr2tc true_val = constant_bool2tc(true);
  const expr2tc expr = not2tc(true_val);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE("Logical NOT constant folding: !false = true", "[logical][not]")
{
  const expr2tc false_val = constant_bool2tc(false);
  const expr2tc expr = not2tc(false_val);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE("De Morgan's law: !(x && y) = !x || !y", "[logical][not][demorgan]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc y = symbol2tc(get_bool_type(), "y");
  const expr2tc and_expr = and2tc(x, y);
  const expr2tc expr = not2tc(and_expr);

  const expr2tc result = expr->simplify();

  REQUIRE(is_or2t(result));
  REQUIRE(is_not2t(to_or2t(result).side_1));
  REQUIRE(to_not2t(to_or2t(result).side_1).value == x);
  REQUIRE(is_not2t(to_or2t(result).side_2));
  REQUIRE(to_not2t(to_or2t(result).side_2).value == y);
}

TEST_CASE("De Morgan's law: !(x || y) = !x && !y", "[logical][not][demorgan]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc y = symbol2tc(get_bool_type(), "y");
  const expr2tc or_expr = or2tc(x, y);
  const expr2tc expr = not2tc(or_expr);

  const expr2tc result = expr->simplify();

  REQUIRE(is_and2t(result));
  REQUIRE(is_not2t(to_and2t(result).side_1));
  REQUIRE(to_not2t(to_and2t(result).side_1).value == x);
  REQUIRE(is_not2t(to_and2t(result).side_2));
  REQUIRE(to_not2t(to_and2t(result).side_2).value == y);
}

TEST_CASE("Logical AND simplification: x && x = x", "[logical][and]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc expr = and2tc(x, x);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Logical AND simplification: x && false = false", "[logical][and]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc false_val = constant_bool2tc(false);
  const expr2tc expr = and2tc(x, false_val);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE("Logical AND simplification: x && true = x", "[logical][and]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc true_val = constant_bool2tc(true);
  const expr2tc expr = and2tc(x, true_val);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Logical OR simplification: x || x = x", "[logical][or]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc expr = or2tc(x, x);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Logical OR simplification: x || false = x", "[logical][or]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc false_val = constant_bool2tc(false);
  const expr2tc expr = or2tc(x, false_val);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Logical OR simplification: x || true = true", "[logical][or]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc true_val = constant_bool2tc(true);
  const expr2tc expr = or2tc(x, true_val);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE("Bitwise AND simplification: x & x = x", "[bitwise][and]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc expr = bitand2tc(get_int_type(32), x, x);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}
TEST_CASE("Bitwise AND simplification: x & 0 = 0", "[bitwise][and]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc expr = bitand2tc(get_int_type(32), x, zero);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
}

TEST_CASE("Bitwise AND constant folding: 12 & 10 = 8", "[bitwise][and]")
{
  // 00...1100
  const expr2tc twelve = constant_int2tc(get_int_type(32), BigInt(12));
  // 00...1010
  const expr2tc ten = constant_int2tc(get_int_type(32), BigInt(10));
  const expr2tc expr = bitand2tc(get_int_type(32), twelve, ten);

  // 00...1000
  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 8);
}

TEST_CASE("Bitwise OR simplification: x | x = x", "[bitwise][or]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc expr = bitor2tc(get_int_type(32), x, x);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Bitwise OR simplification: x | 0 = x", "[bitwise][or]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc expr = bitor2tc(get_int_type(32), x, zero);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Bitwise OR constant folding: 12 | 10 = 14", "[bitwise][or]")
{
  // 00...1100
  const expr2tc twelve = constant_int2tc(get_int_type(32), BigInt(12));
  // 00...1010
  const expr2tc ten = constant_int2tc(get_int_type(32), BigInt(10));
  const expr2tc expr = bitor2tc(get_int_type(32), twelve, ten);

  // 00...1110
  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 14);
}

TEST_CASE("Bitwise XOR simplification: x ^ x = 0", "[bitwise][xor]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc expr = bitxor2tc(get_int_type(32), x, x);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
}

TEST_CASE("Bitwise XOR simplification: x ^ 0 = x", "[bitwise][xor]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc expr = bitxor2tc(get_int_type(32), x, zero);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Bitwise NOT simplification: ~(~x) = x", "[bitwise][not]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc not_x = bitnot2tc(get_int_type(32), x);
  const expr2tc expr = bitnot2tc(get_int_type(32), not_x);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Shift left simplification: x << 0 = x", "[bitwise][shl]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc expr = shl2tc(get_int_type(32), x, zero);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Shift left constant folding: 5 << 2 = 20", "[bitwise][shl]")
{
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc two = constant_int2tc(get_int_type(32), BigInt(2));
  const expr2tc expr = shl2tc(get_int_type(32), five, two);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 20);
}

TEST_CASE(
  "Arithmetic shift right simplification: x >> 0 = x",
  "[bitwise][ashr]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc expr = ashr2tc(get_int_type(32), x, zero);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Equality simplification: x == x = true", "[relational][equality]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc expr = equality2tc(x, x);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE("Equality constant folding: 5 == 5 = true", "[relational][equality]")
{
  const expr2tc five_1 = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc five_2 = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc expr = equality2tc(five_1, five_2);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE("Equality constant folding: 5 == 3 = false", "[relational][equality]")
{
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc expr = equality2tc(five, three);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE("Not-equal simplification: x != x = false", "[relational][notequal]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc expr = notequal2tc(x, x);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE("Less-than simplification: x < x = false", "[relational][lessthan]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc expr = lessthan2tc(x, x);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE("Less-than constant folding: 3 < 5 = true", "[relational][lessthan]")
{
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc expr = lessthan2tc(three, five);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE(
  "Greater-than simplification: x > x = false",
  "[relational][greaterthan]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc expr = greaterthan2tc(x, x);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE(
  "Less-than-or-equal simplification: x <= x = true",
  "[relational][lessthanequal]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc expr = lessthanequal2tc(x, x);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE(
  "Greater-than-or-equal simplification: x >= x = true",
  "[relational][greaterthanequal]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc expr = greaterthanequal2tc(x, x);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE(
  "Unsigned comparison: unsigned >= 0 = true",
  "[relational][greaterthanequal]")
{
  const expr2tc x = symbol2tc(get_uint_type(32), "x");
  const expr2tc zero = constant_int2tc(get_uint_type(32), BigInt(0));
  const expr2tc expr = greaterthanequal2tc(x, zero);

  const expr2tc result = expr->simplify();

  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE("If-then-else simplification: cond ? x : x = x", "[conditional][if]")
{
  const expr2tc cond = symbol2tc(get_bool_type(), "cond");
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc expr = if2tc(get_int_type(32), cond, x, x);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("If-then-else simplification: true ? x : y = x", "[conditional][if]")
{
  const expr2tc true_val = constant_bool2tc(true);
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc y = symbol2tc(get_int_type(32), "y");
  const expr2tc expr = if2tc(get_int_type(32), true_val, x, y);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("If-then-else simplification: false ? x : y = y", "[conditional][if]")
{
  const expr2tc false_val = constant_bool2tc(false);
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc y = symbol2tc(get_int_type(32), "y");
  const expr2tc expr = if2tc(get_int_type(32), false_val, x, y);

  const expr2tc result = expr->simplify();

  REQUIRE(result == y);
}

TEST_CASE(
  "Typecast simplification: typecast(x, same_type) = x",
  "[type][typecast]")
{
  type2tc int_type = get_int_type(32);
  const expr2tc x = symbol2tc(int_type, "x");
  const expr2tc expr = typecast2tc(int_type, x);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE(
  "Complex simplification: (x + 5) == 10 -> x == 5",
  "[complex][equality]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc ten = constant_int2tc(get_int_type(32), BigInt(10));
  const expr2tc add_expr = add2tc(get_int_type(32), x, five);
  const expr2tc expr = equality2tc(add_expr, ten);

  const expr2tc result = expr->simplify();

  REQUIRE(is_equality2t(result));
  const equality2t &eq = to_equality2t(result);
  REQUIRE(eq.side_1 == x);
  REQUIRE(is_constant_int2t(eq.side_2));
  REQUIRE(to_constant_int2t(eq.side_2).value == 5);
}

TEST_CASE("Absorption law: x && (x || y) = x", "[complex][absorption]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc y = symbol2tc(get_bool_type(), "y");
  const expr2tc or_expr = or2tc(x, y);
  const expr2tc expr = and2tc(x, or_expr);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Bitwise absorption: x & (x | y) = x", "[complex][absorption]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc y = symbol2tc(get_int_type(32), "y");
  const expr2tc or_expr = bitor2tc(get_int_type(32), x, y);
  const expr2tc expr = bitand2tc(get_int_type(32), x, or_expr);

  const expr2tc result = expr->simplify();

  REQUIRE(result == x);
}

TEST_CASE("Addition simplification: x + ~x = -1", "[arithmetic][add]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc not_x = bitnot2tc(get_int_type(32), x);
  const expr2tc expr = add2tc(get_int_type(32), x, not_x);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == -1);
}

TEST_CASE("Addition simplification: 0 + x = x", "[arithmetic][add]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc expr = add2tc(get_int_type(32), zero, x);
  const expr2tc result = expr->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(result == x);
}

TEST_CASE("Subtraction simplification: 0 - x = -x", "[arithmetic][sub]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc expr = sub2tc(get_int_type(32), zero, x);
  const expr2tc result = expr->simplify();
  REQUIRE(is_neg2t(result));
  REQUIRE(to_neg2t(result).value == x);
}

TEST_CASE("Subtraction simplification: x - (-y) = x + y", "[arithmetic][sub]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc y = symbol2tc(get_int_type(32), "y");
  const expr2tc neg_y = neg2tc(get_int_type(32), y);
  const expr2tc expr = sub2tc(get_int_type(32), x, neg_y);
  const expr2tc result = expr->simplify();
  REQUIRE(is_add2t(result));
  REQUIRE(to_add2t(result).side_1 == x);
  REQUIRE(to_add2t(result).side_2 == y);
}

TEST_CASE("Multiplication simplification: 0 * x = 0", "[arithmetic][mul]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc mul = mul2tc(get_int_type(32), zero, x);
  const expr2tc result = mul->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
}

TEST_CASE("Multiplication simplification: 1 * x = x", "[arithmetic][mul]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc one = constant_int2tc(get_int_type(32), BigInt(1));
  const expr2tc mul = mul2tc(get_int_type(32), one, x);
  const expr2tc result = mul->simplify();
  REQUIRE(result == x);
}

TEST_CASE("Division simplification: x / x = 1", "[arithmetic][div]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc div = div2tc(get_int_type(32), x, x);
  const expr2tc result = div->simplify();
  REQUIRE(is_nil_expr(result));
}

TEST_CASE("Negation constant folding: -5 = -5", "[arithmetic][neg]")
{
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc expr = neg2tc(get_int_type(32), five);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == -5);
}

TEST_CASE("Absolute value: abs(5) = 5", "[arithmetic][abs]")
{
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc expr = abs2tc(get_int_type(32), five);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 5);
}

TEST_CASE("Absolute value: abs(-5) = 5", "[arithmetic][abs]")
{
  const expr2tc minus_five = constant_int2tc(get_int_type(32), BigInt(-5));
  const expr2tc expr = abs2tc(get_int_type(32), minus_five);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 5);
}

TEST_CASE("Absolute value: abs(0) = 0", "[arithmetic][abs]")
{
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc expr = abs2tc(get_int_type(32), zero);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
}

TEST_CASE("Logical AND simplification: false && x = false", "[logical][and]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc false_val = constant_bool2tc(false);
  const expr2tc expr = and2tc(false_val, x);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE("Logical AND simplification: true && x = x", "[logical][and]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc true_val = constant_bool2tc(true);
  const expr2tc expr = and2tc(true_val, x);
  const expr2tc result = expr->simplify();
  REQUIRE(result == x);
}

TEST_CASE("Logical OR simplification: true || x = true", "[logical][or]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc true_val = constant_bool2tc(true);
  const expr2tc expr = or2tc(true_val, x);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE("Absorption law: x || (x && y) = x", "[logical][or][absorption]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc y = symbol2tc(get_bool_type(), "y");
  const expr2tc and_expr = and2tc(x, y);
  const expr2tc expr = or2tc(x, and_expr);
  const expr2tc result = expr->simplify();
  REQUIRE(result == x);
}

TEST_CASE("Logical XOR: x ^ false = x", "[logical][xor]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc false_val = constant_bool2tc(false);
  const expr2tc expr = xor2tc(x, false_val);
  const expr2tc result = expr->simplify();
  REQUIRE(result == x);
}

TEST_CASE("Logical XOR constant folding: true ^ false = true", "[logical][xor]")
{
  const expr2tc true_val = constant_bool2tc(true);
  const expr2tc false_val = constant_bool2tc(false);
  const expr2tc expr = xor2tc(true_val, false_val);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE("Logical implies: false => x = true", "[logical][implies]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc false_val = constant_bool2tc(false);
  const expr2tc expr = implies2tc(false_val, x);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE("Logical implies: x => true = true", "[logical][implies]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc true_val = constant_bool2tc(true);
  const expr2tc expr = implies2tc(x, true_val);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE("Bitwise AND simplification: x & ~x = 0", "[bitwise][and]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc not_x = bitnot2tc(get_int_type(32), x);
  const expr2tc expr = bitand2tc(get_int_type(32), x, not_x);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
}

TEST_CASE("Bitwise AND simplification: x & -1 = x", "[bitwise][and]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc minus_one = constant_int2tc(get_int_type(32), BigInt(-1));
  const expr2tc expr = bitand2tc(get_int_type(32), x, minus_one);
  const expr2tc result = expr->simplify();
  REQUIRE(result == x);
}

TEST_CASE("Bitwise AND simplification: -1 & x = x", "[bitwise][and]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc minus_one = constant_int2tc(get_int_type(32), BigInt(-1));
  const expr2tc expr = bitand2tc(get_int_type(32), minus_one, x);
  const expr2tc result = expr->simplify();
  REQUIRE(result == x);
}

TEST_CASE(
  "Bitwise AND consensus: (a | ~b) & (a | b) = a",
  "[bitwise][and][complex]")
{
  const expr2tc a = symbol2tc(get_int_type(32), "a");
  const expr2tc b = symbol2tc(get_int_type(32), "b");
  const expr2tc not_b = bitnot2tc(get_int_type(32), b);
  const expr2tc or1 = bitor2tc(get_int_type(32), a, not_b);
  const expr2tc or2 = bitor2tc(get_int_type(32), a, b);
  const expr2tc expr = bitand2tc(get_int_type(32), or1, or2);
  const expr2tc result = expr->simplify();
  REQUIRE(result == a);
}

TEST_CASE("Bitwise OR simplification: x | ~x = -1", "[bitwise][or]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc not_x = bitnot2tc(get_int_type(32), x);
  const expr2tc expr = bitor2tc(get_int_type(32), x, not_x);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == -1);
}

TEST_CASE("Bitwise OR simplification: x | -1 = -1", "[bitwise][or]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc minus_one = constant_int2tc(get_int_type(32), BigInt(-1));
  const expr2tc expr = bitor2tc(get_int_type(32), x, minus_one);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == -1);
}

TEST_CASE("Bitwise OR simplification: -1 | x = -1", "[bitwise][or]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc minus_one = constant_int2tc(get_int_type(32), BigInt(-1));
  const expr2tc expr = bitor2tc(get_int_type(32), minus_one, x);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == -1);
}

TEST_CASE("Bitwise OR absorption: x | (x & y) = x", "[bitwise][or][absorption]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc y = symbol2tc(get_int_type(32), "y");
  const expr2tc and_expr = bitand2tc(get_int_type(32), x, y);
  const expr2tc expr = bitor2tc(get_int_type(32), x, and_expr);
  const expr2tc result = expr->simplify();
  REQUIRE(result == x);
}

TEST_CASE("Bitwise XOR constant folding: 12 ^ 10 = 6", "[bitwise][xor]")
{
  // 1100 ^ 1010 = 0110 = 6
  const expr2tc twelve = constant_int2tc(get_int_type(32), BigInt(12));
  const expr2tc ten = constant_int2tc(get_int_type(32), BigInt(10));
  const expr2tc expr = bitxor2tc(get_int_type(32), twelve, ten);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 6);
}

TEST_CASE("Bitwise NOT constant folding: ~5 for 8-bit", "[bitwise][not]")
{
  const expr2tc five = constant_int2tc(get_int_type(8), BigInt(5));
  const expr2tc expr = bitnot2tc(get_int_type(8), five);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  // ~5 in 8-bit signed = -6 (two's complement)
  REQUIRE(to_constant_int2t(result).value == -6);
}

TEST_CASE(
  "Logical shift right constant folding: 20 >>> 2 = 5",
  "[bitwise][lshr]")
{
  const expr2tc twenty = constant_int2tc(get_uint_type(32), BigInt(20));
  const expr2tc two = constant_int2tc(get_uint_type(32), BigInt(2));
  const expr2tc expr = lshr2tc(get_uint_type(32), twenty, two);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 5);
}

TEST_CASE(
  "Arithmetic shift right constant folding: 20 >> 2 = 5",
  "[bitwise][ashr]")
{
  const expr2tc twenty = constant_int2tc(get_int_type(32), BigInt(20));
  const expr2tc two = constant_int2tc(get_int_type(32), BigInt(2));
  const expr2tc expr = ashr2tc(get_int_type(32), twenty, two);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 5);
}

TEST_CASE("Casting true to a 1-bit type wraps", "[typecast]")
{
  const auto cast = [](const type2tc &type) {
    const expr2tc result = typecast2tc(type, gen_true_expr())->simplify();
    REQUIRE(is_constant_int2t(result));
    return to_constant_int2t(result).value;
  };
  REQUIRE(cast(signedbv_type2tc(1)) == -1);
  REQUIRE(cast(unsignedbv_type2tc(1)) == 1);
  REQUIRE(cast(signedbv_type2tc(2)) == 1);
}

TEST_CASE("Not-equal constant folding: 5 != 3 = true", "[relational][notequal]")
{
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc expr = notequal2tc(five, three);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE(
  "Not-equal constant folding: 5 != 5 = false",
  "[relational][notequal]")
{
  const expr2tc five_1 = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc five_2 = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc expr = notequal2tc(five_1, five_2);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE("Less-than constant folding: 5 < 3 = false", "[relational][lessthan]")
{
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc expr = lessthan2tc(five, three);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE(
  "Greater-than constant folding: 5 > 3 = true",
  "[relational][greaterthan]")
{
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc expr = greaterthan2tc(five, three);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE(
  "Greater-than constant folding: 3 > 5 = false",
  "[relational][greaterthan]")
{
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc expr = greaterthan2tc(three, five);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE(
  "Less-than-or-equal constant folding: 3 <= 5 = true",
  "[relational][lessthanequal]")
{
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc expr = lessthanequal2tc(three, five);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE(
  "Less-than-or-equal constant folding: 5 <= 3 = false",
  "[relational][lessthanequal]")
{
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc expr = lessthanequal2tc(five, three);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE(
  "Less-than-or-equal constant folding: 5 <= 5 = true",
  "[relational][lessthanequal]")
{
  const expr2tc five_1 = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc five_2 = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc expr = lessthanequal2tc(five_1, five_2);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE(
  "Greater-than-or-equal constant folding: 5 >= 3 = true",
  "[relational][greaterthanequal]")
{
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc expr = greaterthanequal2tc(five, three);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE(
  "Greater-than-or-equal constant folding: 3 >= 5 = false",
  "[relational][greaterthanequal]")
{
  const expr2tc three = constant_int2tc(get_int_type(32), BigInt(3));
  const expr2tc five = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc expr = greaterthanequal2tc(three, five);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE(
  "Greater-than-or-equal constant folding: 5 >= 5 = true",
  "[relational][greaterthanequal]")
{
  const expr2tc five_1 = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc five_2 = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc expr = greaterthanequal2tc(five_1, five_2);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE(
  "If-then-else simplification: cond ? true : false = cond",
  "[conditional][if]")
{
  const expr2tc cond = symbol2tc(get_bool_type(), "cond");
  const expr2tc true_val = constant_bool2tc(true);
  const expr2tc false_val = constant_bool2tc(false);
  const expr2tc expr = if2tc(get_bool_type(), cond, true_val, false_val);
  const expr2tc result = expr->simplify();
  REQUIRE(result == cond);
}

TEST_CASE(
  "If-then-else simplification: cond ? false : true = !cond",
  "[conditional][if]")
{
  const expr2tc cond = symbol2tc(get_bool_type(), "cond");
  const expr2tc true_val = constant_bool2tc(true);
  const expr2tc false_val = constant_bool2tc(false);
  const expr2tc expr = if2tc(get_bool_type(), cond, false_val, true_val);
  const expr2tc result = expr->simplify();
  REQUIRE(is_not2t(result));
  REQUIRE(to_not2t(result).value == cond);
}

TEST_CASE("object_size regression", "[pointer_object]")
{
  // x: char[50]
  // OFFSET_OF(&x[0] + 10) = 10

  const type2tc arr_t = array_type2tc(
    get_int_type(8), constant_int2tc(get_uint_type(64), BigInt(50)), false);

  const expr2tc x = symbol2tc(arr_t, "x");
  const expr2tc zero_index =
    index2tc(get_int_type(8), x, gen_zero(get_int_type(64)));

  const expr2tc side_1 = address_of2tc(get_int_type(8), zero_index);

  const expr2tc side_2 = constant_int2tc(get_int_type(32), BigInt(10));

  config.ansi_c.address_width = 64;
  const expr2tc pointer_offset = pointer_offset2tc(
    get_int_type(config.ansi_c.address_width),
    add2tc(pointer_type2tc(get_int_type(8)), side_1, side_2));

  const expr2tc result = pointer_offset->simplify();

  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 10);
}

TEST_CASE(
  "byte_extract(byte_update(src, OFF, v), OFF) folds when in bounds",
  "[byte][simplify]")
{
  // For an in-bounds offset the read-after-write fold is sound: SMT
  // byte_update writes the byte at OFF, then byte_extract at the same OFF
  // reads it back as v.
  const type2tc u32 = get_uint_type(32);
  const type2tc u8 = get_uint_type(8);
  const expr2tc src = symbol2tc(u32, "src");
  const expr2tc v = symbol2tc(u8, "v");
  const expr2tc off = constant_int2tc(get_int_type(32), BigInt(1));
  const expr2tc bu = byte_update2tc(u32, src, off, v, false);
  const expr2tc be = byte_extract2tc(u8, bu, off, false);

  const expr2tc result = be->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(result == v);
}

TEST_CASE(
  "byte_extract of a struct's bits reads the member that holds the byte",
  "[byte][simplify]")
{
  // struct { u32 word; struct { bool on; u8 tag; } in[2]; }
  const type2tc u8 = get_uint8_type();
  const type2tc u32 = get_uint_type(32);
  const std::vector<irep_idt> names{"on", "tag"};
  const type2tc inner = struct_type2tc(
    std::vector<type2tc>{get_bool_type(), u8}, names, names, "inner", false);
  const type2tc pair =
    array_type2tc(inner, constant_int2tc(size_type2(), 2), false);
  const std::vector<irep_idt> outer_names{"word", "in"};
  const type2tc outer = struct_type2tc(
    std::vector<type2tc>{u32, pair}, outer_names, outer_names, "outer", false);

  const auto element = [&](bool on, unsigned tag) {
    return constant_struct2tc(
      inner,
      std::vector<expr2tc>{
        on ? gen_true_expr() : gen_false_expr(), constant_int2tc(u8, tag)});
  };
  const expr2tc word = symbol2tc(u32, "word");
  const expr2tc object = constant_struct2tc(
    outer,
    std::vector<expr2tc>{
      word,
      constant_array2tc(
        pair, std::vector<expr2tc>{element(false, 9), element(true, 7)})});

  for (const bool big_endian : {false, true})
  {
    const auto byte = [&](int offset) {
      return byte_extract2tc(
        u8,
        bitcast2tc(get_uint_type(64), object),
        constant_int2tc(ptraddr_type2(), offset),
        big_endian);
    };
    const auto folded = [&](int offset) {
      const expr2tc result = byte(offset)->simplify();
      REQUIRE(!is_nil_expr(result));
      REQUIRE(is_constant_int2t(result));
      return to_constant_int2t(result).value.to_int64();
    };
    REQUIRE(folded(4) == 0);
    REQUIRE(folded(5) == 9);
    REQUIRE(folded(6) == 1);
    REQUIRE(folded(7) == 7);

    // A byte of the symbolic member is taken from that member alone.
    REQUIRE(
      byte(1)->simplify() ==
      byte_extract2tc(
        u8, word, constant_int2tc(ptraddr_type2(), 1), big_endian));
    // Past the end, the solver's out-of-bounds value stays.
    const expr2tc past = byte(8)->simplify();
    REQUIRE((is_nil_expr(past) || !is_constant_int2t(past)));
  }
}

TEST_CASE(
  "byte_extract keeps a byte of a member that the model has no value for",
  "[byte][simplify]")
{
  const type2tc u8 = get_uint8_type();
  const type2tc pair =
    array_type2tc(u8, constant_int2tc(size_type2(), 2), false);
  const std::vector<irep_idt> names{"bytes", "count"};
  const type2tc table = struct_type2tc(
    std::vector<type2tc>{pair, u8}, names, names, "table", false);
  const expr2tc value = constant_struct2tc(
    table, std::vector<expr2tc>{expr2tc(), constant_int2tc(u8, 3)});
  const auto byte = [&](int offset) {
    return byte_extract2tc(
             u8,
             bitcast2tc(get_uint_type(24), value),
             constant_int2tc(ptraddr_type2(), offset),
             false)
      ->simplify();
  };
  const expr2tc unknown = byte(0);
  REQUIRE((is_nil_expr(unknown) || !is_constant_int2t(unknown)));
  REQUIRE(byte(2) == constant_int2tc(u8, 3));
}

TEST_CASE(
  "Bitwise reassoc: skip fold for >64-bit destination types",
  "[bitwise][reassoc][wide]")
{
  // bitwise_fold uses a 64-bit round-trip, which can't preserve
  // sign-extension above bit 63 for signedbv > 64. (s128)-2 & (s128)-4
  // would fold via uint64 to 2^64-4 and from_integer would zero-extend
  // to the destination — wrong, since the correct result is -4 in s128.
  // Refuse the fold entirely for >64-bit destination types.
  const type2tc s128 = signedbv_type2tc(128);
  const expr2tc x = symbol2tc(s128, "x");
  const expr2tc neg2 = constant_int2tc(s128, BigInt(-2));
  const expr2tc neg4 = constant_int2tc(s128, BigInt(-4));
  // Build a chain (x & -2) & -4 — reassoc would try to fold the
  // constants. With the >64-bit guard, the fold is refused.
  const expr2tc inner = bitand2tc(s128, x, neg2);
  const expr2tc outer = bitand2tc(s128, inner, neg4);

  const expr2tc result = outer->simplify();

  // The result must NOT contain a positive 2^64-4 constant — that would
  // be the buggy zero-extended fold.
  std::function<bool(const expr2tc &)> contains_buggy =
    [&](const expr2tc &e) -> bool {
    if (is_constant_int2t(e))
    {
      const BigInt &v = to_constant_int2t(e).value;
      // 2^64 - 4 = 18446744073709551612.
      return v == BigInt::power2(64) - 4;
    }
    bool found = false;
    e->foreach_operand([&](const expr2tc &s) {
      if (!is_nil_expr(s) && contains_buggy(s))
        found = true;
    });
    return found;
  };
  if (!is_nil_expr(result))
    REQUIRE_FALSE(contains_buggy(result));
}

TEST_CASE(
  "Short-circuit pre-pass: if(true, x, dead) folds without walking dead arm",
  "[short-circuit][simplify]")
{
  // Pin contract: when the top-level expression is and/or/if, the
  // simplifier tries do_simplify() before the operand walk. For
  // if(true, x, dead) that returns x directly, and the dead arm is
  // never simplified — useful both for cheap short-circuit and to
  // avoid dyn_sized_array_excp on a dead arm aborting the whole fold.
  const type2tc i32 = get_int_type(32);
  const expr2tc x = symbol2tc(i32, "x");
  const expr2tc dead = symbol2tc(i32, "dead");
  const expr2tc cond = gen_true_expr();
  const expr2tc sel = if2tc(i32, cond, x, dead);

  const expr2tc result = sel->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(result == x);
}

TEST_CASE(
  "Short-circuit pre-pass: false && X folds to false",
  "[short-circuit][simplify]")
{
  const type2tc bool_t = get_bool_type();
  const expr2tc f = gen_false_expr();
  const expr2tc x = symbol2tc(bool_t, "x");
  const expr2tc a = and2tc(f, x);
  const expr2tc result = a->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}

TEST_CASE(
  "Short-circuit pre-pass: true || X folds to true",
  "[short-circuit][simplify]")
{
  const type2tc bool_t = get_bool_type();
  const expr2tc t = gen_true_expr();
  const expr2tc x = symbol2tc(bool_t, "x");
  const expr2tc o = or2tc(t, x);
  const expr2tc result = o->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == true);
}

TEST_CASE(
  "Reassoc: nested chain inside same-chain child still canonicalizes",
  "[arithmetic][reassoc][nested]")
{
  // x + (y + ((a*2)*(b*3))) — the inner add is a same-chain child of
  // the outer add, but the mul subtree under it is a *different* chain
  // kind. An earlier version of operand-walk suppression OR'd a
  // "same-chain" bit into the operand's suppress_reassoc, which then
  // propagated through to the mul grandchild and disabled its reassoc.
  // After the fix, the mul should still canonicalize into 6*a*b.
  const type2tc i32 = get_int_type(32);
  const expr2tc x = symbol2tc(i32, "x");
  const expr2tc y = symbol2tc(i32, "y");
  const expr2tc a = symbol2tc(i32, "a");
  const expr2tc b = symbol2tc(i32, "b");
  const expr2tc two = constant_int2tc(i32, BigInt(2));
  const expr2tc three = constant_int2tc(i32, BigInt(3));
  const expr2tc a2 = mul2tc(i32, a, two);
  const expr2tc b3 = mul2tc(i32, b, three);
  const expr2tc m = mul2tc(i32, a2, b3);
  const expr2tc inner = add2tc(i32, y, m);
  const expr2tc outer = add2tc(i32, x, inner);

  const expr2tc result = outer->simplify();
  REQUIRE(!is_nil_expr(result));

  // After fold the mul subtree must contain a 6, with neither a 2 nor
  // a 3 surviving (those would mean reassoc was suppressed).
  std::function<bool(const expr2tc &, const BigInt &)> contains_literal =
    [&](const expr2tc &e, const BigInt &lit) -> bool {
    if (is_constant_int2t(e) && to_constant_int2t(e).value == lit)
      return true;
    bool found = false;
    e->foreach_operand([&](const expr2tc &s) {
      if (!is_nil_expr(s) && contains_literal(s, lit))
        found = true;
    });
    return found;
  };
  REQUIRE(contains_literal(result, BigInt(6)));
  const bool both =
    contains_literal(result, BigInt(2)) && contains_literal(result, BigInt(3));
  REQUIRE_FALSE(both);
}

TEST_CASE(
  "Concat: contiguous LE byte_extracts collapse to source",
  "[concat][simplify]")
{
  // concat(byte_extract(x:u32, 3), byte_extract(x:u32, 2),
  //        byte_extract(x:u32, 1), byte_extract(x:u32, 0))
  // is the little-endian reconstruction of x. After simplification it
  // should fold back to x. The collect_leaves change must not break
  // this fold — the lambda walks side_1/side_2 directly instead of
  // cloning the outer concat.
  const type2tc u32 = unsignedbv_type2tc(32);
  const type2tc u8 = unsignedbv_type2tc(8);
  const type2tc i32 = signedbv_type2tc(32);
  const expr2tc x = symbol2tc(u32, "x");
  auto bx = [&](unsigned off) {
    return byte_extract2tc(
      u8, x, constant_int2tc(i32, BigInt(off)), false /* little endian */);
  };
  // Build concat(bx(3), concat(bx(2), concat(bx(1), bx(0))))
  const expr2tc inner = concat2tc(unsignedbv_type2tc(16), bx(1), bx(0));
  const expr2tc mid = concat2tc(unsignedbv_type2tc(24), bx(2), inner);
  const expr2tc outer = concat2tc(u32, bx(3), mid);

  const expr2tc result = outer->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(result == x);
}

TEST_CASE(
  "Shift combine: refuse fold when sum doesn't fit shift-count type",
  "[shift][simplify]")
{
  // (u128 x << u5(20)) << u5(20). The combined count (40) doesn't fit
  // in u5 (range 0..31), so building from_integer(40, u5) would wrap to
  // 8 and produce x << 8 instead of x << 40. Refuse the fold.
  const type2tc u128 = unsignedbv_type2tc(128);
  const type2tc u5 = unsignedbv_type2tc(5);
  const expr2tc x = symbol2tc(u128, "x");
  const expr2tc twenty = constant_int2tc(u5, BigInt(20));
  const expr2tc inner = shl2tc(u128, x, twenty);
  const expr2tc outer = shl2tc(u128, inner, twenty);

  const expr2tc result = outer->simplify();

  // Either nil (no fold) or a structurally unchanged outer shl. The key
  // contract: the result must NOT be a single x << 8.
  if (!is_nil_expr(result))
  {
    REQUIRE(is_shl2t(result));
    const shl2t &s = to_shl2t(result);
    // If folded, the shift amount must be the correct 40 in some wider
    // representation — never the wrapped value 8 in u5.
    if (is_constant_int2t(s.side_2))
    {
      const BigInt &amt = to_constant_int2t(s.side_2).value;
      REQUIRE_FALSE(amt == BigInt(8));
    }
  }
}

TEST_CASE("popcount: signed -1 has all bits set", "[popcount][simplify]")
{
  // -1 in signedbv 32 has 32 one-bits in two's complement. The previous
  // implementation counted '1' chars in integer2string(value, 2), which
  // produced "-1" for negative values and reported just one '1'. Use
  // integer2binary at the operand width.
  const type2tc s32 = signedbv_type2tc(32);
  const expr2tc minus_one = constant_int2tc(s32, BigInt(-1));
  const expr2tc pc = popcount2tc(minus_one);
  const expr2tc result = pc->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 32);
}

TEST_CASE("bswap: u32 0x12345678 -> 0x78563412", "[bswap][simplify]")
{
  // Sanity check that the basic bswap fold still works after the
  // negative-value normalization fix.
  const type2tc u32 = get_uint_type(32);
  const expr2tc v = constant_int2tc(u32, BigInt(0x12345678));
  const expr2tc bs = bswap2tc(u32, v);
  const expr2tc result = bs->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == BigInt(0x78563412));
}

TEST_CASE("bswap: signedbv 32 -1 stays all-ones", "[bswap][simplify]")
{
  // -1 is 0xFFFFFFFF in two's complement; byte-reversing all-ones
  // yields all-ones. The previous fold computed `(v >> bit) % 256`
  // on a signed BigInt -1, which gives signed-magnitude byte values
  // that don't combine back into 0xFFFFFFFF. After normalizing to the
  // unsigned bit pattern, the result must still be -1 in signed form.
  const type2tc s32 = signedbv_type2tc(32);
  const expr2tc v = constant_int2tc(s32, BigInt(-1));
  const expr2tc bs = bswap2tc(s32, v);
  const expr2tc result = bs->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == BigInt(-1));
}

TEST_CASE(
  "byte_update with huge constant offset returns nil instead of throwing",
  "[byte][simplify]")
{
  // Pin overflow safety: a constant byte_update offset near UINT64_MAX/8
  // must NOT trigger string::replace at a position past end. The
  // simplifier should bail out (return nil) rather than throw.
  const type2tc u32 = get_uint_type(32);
  const type2tc u8 = get_uint_type(8);
  // Source: 4-byte constant 0
  const expr2tc src = constant_int2tc(u32, BigInt(0));
  // Update value: a constant byte
  const expr2tc v = constant_int2tc(u8, BigInt(0xAB));
  // Offset: huge, within uint64 but src_offset * 8 must overflow size
  // checks once added to value.length()
  const BigInt huge_offset = (BigInt(1) << 60);
  const expr2tc off = constant_int2tc(get_uint_type(64), huge_offset);
  const expr2tc bu = byte_update2tc(u32, src, off, v, false);

  // Must not throw.
  const expr2tc result = bu->simplify();
  // Either nil (refused) or a structurally-unchanged byte_update; the
  // contract is: no exception, and the simplifier doesn't fabricate a
  // value at the impossible position.
  if (!is_nil_expr(result))
    REQUIRE(is_byte_update2t(result));
}

TEST_CASE(
  "byte_extract(byte_update(src, OOB, v), OOB) is not folded",
  "[byte][simplify]")
{
  // For an out-of-bounds offset the SMT byte_update is a no-op (returns
  // src unchanged) and byte_extract returns the OOB sentinel. Folding to
  // the update value would replace those backend semantics with the
  // would-be-written byte, hiding any OOB-read effect.
  const type2tc u32 = get_uint_type(32);
  const type2tc u8 = get_uint_type(8);
  const expr2tc src = symbol2tc(u32, "src");
  const expr2tc v = symbol2tc(u8, "v");
  // u32 has 4 bytes; offset 5 is OOB.
  const expr2tc off_oob = constant_int2tc(get_int_type(32), BigInt(5));
  const expr2tc bu = byte_update2tc(u32, src, off_oob, v, false);
  const expr2tc be = byte_extract2tc(u8, bu, off_oob, false);

  const expr2tc result = be->simplify();
  // Either nil (no fold) or unchanged shape — the key property is that
  // we do NOT collapse to v.
  if (!is_nil_expr(result))
    REQUIRE_FALSE(result == v);
}

TEST_CASE("bool->int->bool: (int)b != 0 = b", "[typecast][bool]")
{
  const expr2tc b = symbol2tc(get_bool_type(), "b");
  const expr2tc widened = typecast2tc(get_int_type(32), b);
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));

  const expr2tc result = notequal2tc(widened, zero)->simplify();

  REQUIRE(!is_nil_expr(result));
  REQUIRE(result == b);
}

TEST_CASE("bool->int->bool: 0 != (int)b = b", "[typecast][bool]")
{
  const expr2tc b = symbol2tc(get_bool_type(), "b");
  const expr2tc widened = typecast2tc(get_int_type(32), b);
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));

  const expr2tc result = notequal2tc(zero, widened)->simplify();

  REQUIRE(!is_nil_expr(result));
  REQUIRE(result == b);
}

TEST_CASE("bool->int->bool: (int)b == 0 = !b", "[typecast][bool]")
{
  const expr2tc b = symbol2tc(get_bool_type(), "b");
  const expr2tc widened = typecast2tc(get_int_type(32), b);
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));

  const expr2tc result = equality2tc(widened, zero)->simplify();

  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_not2t(result));
  REQUIRE(to_not2t(result).value == b);
}

TEST_CASE("bool->int->bool: (_Bool)(int)b = b", "[typecast][bool]")
{
  const expr2tc b = symbol2tc(get_bool_type(), "b");
  const expr2tc widened = typecast2tc(get_int_type(32), b);

  const expr2tc result = typecast2tc(get_bool_type(), widened)->simplify();

  REQUIRE(!is_nil_expr(result));
  REQUIRE(result == b);
}

TEST_CASE("bool->int->bool: an int operand is not a bool", "[typecast][bool]")
{
  // (int)(short)i != 0 must keep the comparison: i is not known to be 0 or 1.
  const expr2tc i = symbol2tc(get_int_type(16), "i");
  const expr2tc widened = typecast2tc(get_int_type(32), i);
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));

  const expr2tc result = notequal2tc(widened, zero)->simplify();

  if (!is_nil_expr(result))
    REQUIRE_FALSE(result == i);
}

TEST_CASE("int->bool->int does not fold", "[typecast][bool]")
{
  // (int)(_Bool)i keeps only whether i was non-zero, so it is not i.
  const expr2tc i = symbol2tc(get_int_type(32), "i");
  const expr2tc narrowed = typecast2tc(get_bool_type(), i);

  const expr2tc result = typecast2tc(get_int_type(32), narrowed)->simplify();

  if (!is_nil_expr(result))
    REQUIRE_FALSE(result == i);
}

// TODO: Tests that should be valid but... not yet!

TEST_CASE("Boolean constants compare: true != false", "[relation][bool]")
{
  const expr2tc expr = notequal2tc(gen_true_expr(), gen_false_expr());
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value);
}
TEST_CASE("Boolean constants compare: true == false", "[relation][bool]")
{
  const expr2tc expr = equality2tc(gen_true_expr(), gen_false_expr());
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(!to_constant_bool2t(result).value);
}
TEST_CASE("A symbolic boolean comparison is left alone", "[relation][bool]")
{
  const expr2tc b = symbol2tc(get_bool_type(), "b");
  const expr2tc expr = notequal2tc(b, gen_false_expr());
  // simplify() returns nil when it changes nothing.
  const expr2tc result = expr->simplify();
  REQUIRE((is_nil_expr(result) || !is_constant_bool2t(result)));
}

// --- Fixedbv constant-fold pins -------------------------------------------
// The other cases here reach only the bv and bool arms of the constant-kind
// dispatch ladders; these pin the fixedbv arm, in both the arithmetic
// (simplify_arith_2ops) and the by-reference relation (simplify_constant_
// relation) callers.
static type2tc q32_32()
{
  return fixedbv_type2tc(64, 32); // 64-bit fixedbv, 32 integer bits
}
static expr2tc fixedbv_const(const type2tc &t, long v)
{
  fixedbvt f(fixedbv_spect(to_fixedbv_type(t)));
  f.from_integer(BigInt(v));
  return constant_fixedbv2tc(f);
}

TEST_CASE("Fixedbv constant fold: 3 + 5 = 8", "[arithmetic][add][fixedbv]")
{
  const type2tc fbv = q32_32();
  const expr2tc expr =
    add2tc(fbv, fixedbv_const(fbv, 3), fixedbv_const(fbv, 5));
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_fixedbv2t(result));
  REQUIRE(to_constant_fixedbv2t(result).value.to_integer() == 8);
}

TEST_CASE(
  "Fixedbv constant relation: 3 < 5 = true",
  "[relation][lessthan][fixedbv]")
{
  const type2tc fbv = q32_32();
  const expr2tc expr =
    lessthan2tc(fixedbv_const(fbv, 3), fixedbv_const(fbv, 5));
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value);
}

TEST_CASE(
  "Fixedbv constant relation: 3 == 5 = false",
  "[relation][equality][fixedbv]")
{
  // Distinct operands so the x==x identity shortcut does not pre-empt the
  // fixedbv relation arm -- this must reach the constant-fold dispatch.
  const type2tc fbv = q32_32();
  const expr2tc expr =
    equality2tc(fixedbv_const(fbv, 3), fixedbv_const(fbv, 5));
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(!to_constant_bool2t(result).value);
}

TEST_CASE(
  "Fixedbv symbolic relation is left alone",
  "[relation][lessthan][fixedbv]")
{
  // A symbolic fixedbv operand: the fixedbv relation arm fires but the functor
  // declines to fold, so the relation is left unchanged.
  const type2tc fbv = q32_32();
  const expr2tc s = symbol2tc(fbv, "s");
  const expr2tc expr = lessthan2tc(s, fixedbv_const(fbv, 5));
  const expr2tc result = expr->simplify();
  REQUIRE((is_nil_expr(result) || is_lessthan2t(result)));
}

TEST_CASE("Array lambda read: (lambda j. j + 1)[3] = 4", "[array_lambda]")
{
  const type2tc int32 = get_int_type(32);
  const type2tc arr =
    array_type2tc(int32, constant_int2tc(int32, BigInt(10)), false);
  const expr2tc j = symbol2tc(int32, "j");
  const expr2tc lambda = array_lambda2tc(
    arr, j, add2tc(int32, j, constant_int2tc(int32, BigInt(1))));
  const expr2tc result =
    index2tc(int32, lambda, constant_int2tc(int32, BigInt(3)))->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 4);
}

TEST_CASE(
  "Array lambda read leaves an inner lambda binding the same name",
  "[array_lambda]")
{
  const type2tc int32 = get_int_type(32);
  const type2tc arr =
    array_type2tc(int32, constant_int2tc(int32, BigInt(10)), false);
  const type2tc bools =
    array_type2tc(get_bool_type(), constant_int2tc(int32, BigInt(10)), false);
  const expr2tc j = symbol2tc(int32, "j");
  const expr2tc inner = array_lambda2tc(arr, j, j);
  const expr2tc outer =
    array_lambda2tc(bools, j, equality2tc(inner, symbol2tc(arr, "a")));
  const expr2tc result =
    index2tc(get_bool_type(), outer, constant_int2tc(int32, BigInt(3)))
      ->simplify();
  REQUIRE(is_equality2t(result));
  REQUIRE(to_equality2t(result).side_1 == inner);
}

TEST_CASE("Store on an array lambda stays a lambda", "[array_lambda]")
{
  const type2tc int32 = get_int_type(32);
  const type2tc int64 = get_int_type(64);
  const type2tc arr =
    array_type2tc(int32, constant_int2tc(int32, BigInt(10)), false);
  const expr2tc j = symbol2tc(int32, "j");
  const expr2tc lambda = array_lambda2tc(
    arr, j, add2tc(int32, j, constant_int2tc(int32, BigInt(1))));
  // The index has another width than the binder.
  const expr2tc stored = with2tc(
                           arr,
                           lambda,
                           constant_int2tc(int64, BigInt(3)),
                           constant_int2tc(int32, BigInt(7)))
                           ->simplify();
  REQUIRE(is_array_lambda2t(stored));
  auto read = [&](int x) {
    const expr2tc r =
      index2tc(int32, stored, constant_int2tc(int64, BigInt(x)))->simplify();
    REQUIRE(is_constant_int2t(r));
    return to_constant_int2t(r).value;
  };
  REQUIRE(read(3) == 7);
  REQUIRE(read(4) == 5);
}

static void substitute(expr2tc &e, const irep_idt &name, const expr2tc &value)
{
  if (is_symbol2t(e) && to_symbol2t(e).thename == name)
    e = value;
  else
    e->Foreach_operand([&](expr2tc &op) { substitute(op, name, value); });
}

static std::size_t chain_length(expr2tc e)
{
  std::size_t n = 0;
  for (; is_with2t(e); e = expr2tc(to_with2t(e).source_value))
    ++n;
  return n;
}

/// chain[index] must read the same value before and after simplification for
/// every value of the 8-bit symbols i and j, and keep \p kept updates.
static void
check_chain_read(const expr2tc &chain, const expr2tc &index, std::size_t kept)
{
  const type2tc u8 = get_uint_type(8);
  const expr2tc read = index2tc(u8, chain, index);
  const expr2tc simplified = read->simplify();
  const expr2tc &after = is_nil_expr(simplified) ? read : simplified;
  REQUIRE(is_index2t(after));
  REQUIRE(chain_length(to_index2t(after).source_value) == kept);

  auto value_at = [&](expr2tc e, unsigned i, unsigned j) {
    substitute(e, "i", constant_int2tc(u8, BigInt(i)));
    substitute(e, "j", constant_int2tc(u8, BigInt(j)));
    simplify(e);
    REQUIRE(is_constant_int2t(e));
    return to_constant_int2t(e).value;
  };
  for (unsigned i = 0; i < 256; ++i)
    for (unsigned j : {0u, 1u, 63u, 64u, 255u})
      REQUIRE(value_at(after, i, j) == value_at(read, i, j));
}

TEST_CASE("A read drops the updates its low bits rule out", "[array][with]")
{
  const type2tc u8 = get_uint_type(8);
  const type2tc s8 = get_int_type(8);
  const type2tc u16 = get_uint_type(16);
  const type2tc u67 = get_uint_type(67);
  const type2tc arr =
    array_type2tc(u8, constant_int2tc(u16, BigInt(1024)), false);
  const expr2tc i = symbol2tc(u8, "i");
  const expr2tc j = symbol2tc(u8, "j");
  auto num = [](const type2tc &t, const BigInt &v) {
    return constant_int2tc(t, v);
  };
  auto mul = [&](const expr2tc &e, unsigned c) {
    return mul2tc(e->type, e, num(e->type, c));
  };
  auto add = [&](const expr2tc &e, unsigned c) {
    return add2tc(e->type, e, num(e->type, c));
  };

  expr2tc chain = constant_array_of2tc(arr, num(u8, 0));
  for (unsigned k = 0; k < 64; ++k)
    chain = with2tc(arr, chain, num(u16, k), num(u8, k + 1));

  SECTION("a scaled index")
  {
    check_chain_read(chain, mul(i, 4), 16);
    check_chain_read(chain, add(mul(i, 4), 3), 16);
    check_chain_read(chain, add(mul(i, 6), 1), 32);
    check_chain_read(chain, mul(add(mul(i, 2), 1), 2), 16);
    // i * 4 - 3 is 1 modulo 4.
    check_chain_read(
      chain,
      typecast2tc(
        u8, add2tc(s8, mul(typecast2tc(s8, i), 4), num(s8, BigInt(-3)))),
      16);
  }
  SECTION("a cast keeps the low bits, whatever the signs")
  {
    check_chain_read(chain, typecast2tc(u16, mul(i, 4)), 16);
    check_chain_read(chain, typecast2tc(u8, mul(typecast2tc(s8, i), 4)), 16);
    check_chain_read(chain, typecast2tc(u8, mul(typecast2tc(u16, i), 8)), 8);
  }
  SECTION("an unsigned division by a power of two shifts them")
  {
    const expr2tc wide = typecast2tc(u67, mul(i, 4));
    check_chain_read(
      chain, typecast2tc(u16, div2tc(u67, mul(wide, 8), num(u67, 8))), 16);
    check_chain_read(chain, div2tc(u8, add(mul(i, 8), 6), num(u8, 2)), 16);
    check_chain_read(chain, div2tc(u8, mul(i, 4), num(u8, 3)), 64);
    check_chain_read(chain, div2tc(u8, mul(i, 4), num(u8, 4)), 64);
    // 2^66 does not fit the 64 bits tracked.
    const expr2tc big = num(u67, power(2, 66));
    check_chain_read(
      chain, typecast2tc(u16, div2tc(u67, add(mul(wide, 8), 1), big)), 64);
  }
  SECTION("nothing is known of a signed quotient or a bare symbol")
  {
    const expr2tc s = add(mul(typecast2tc(s8, i), 4), 1);
    check_chain_read(chain, typecast2tc(u8, div2tc(s8, s, num(s8, 2))), 64);
    check_chain_read(chain, i, 64);
  }
  SECTION("an update at a symbolic index is dropped the same way")
  {
    const expr2tc below = with2tc(arr, chain, add(mul(j, 4), 1), num(u8, 99));
    const expr2tc hit = with2tc(arr, below, mul(j, 4), num(u8, 98));
    check_chain_read(hit, mul(i, 4), 17);
    check_chain_read(hit, add(mul(i, 4), 1), 17);
  }
}

TEST_CASE(
  "The distance between two integer addresses keeps the added offset",
  "[arithmetic][sub][address_of]")
{
  const type2tc u32 = get_uint_type(32);
  const type2tc u64 = get_uint_type(64);
  const type2tc s32 = get_int_type(32);
  const type2tc arr =
    array_type2tc(s32, constant_int2tc(u64, BigInt(16)), false);
  const expr2tc k = symbol2tc(u64, "k");
  auto num = [&](const BigInt &v) { return constant_int2tc(u64, v); };
  auto element = [&](const char *name, unsigned i) {
    return typecast2tc(
      u64, address_of2tc(s32, index2tc(s32, symbol2tc(arr, name), num(i))));
  };
  auto whole = [&](const char *name) {
    return typecast2tc(u64, address_of2tc(arr, symbol2tc(arr, name)));
  };
  auto distance = [&](const expr2tc &a, const expr2tc &b) {
    return sub2tc(u64, a, b)->simplify();
  };

  SECTION("one object at the same offset")
  {
    REQUIRE(distance(add2tc(u64, element("a", 0), k), whole("a")) == k);
    REQUIRE(distance(add2tc(u64, k, element("a", 0)), whole("a")) == k);
  }
  SECTION("one object at different offsets")
  {
    const expr2tc ahead = distance(add2tc(u64, element("a", 2), k), whole("a"));
    REQUIRE(ahead == add2tc(u64, k, num(8)));
    const expr2tc behind =
      distance(add2tc(u64, element("a", 1), k), element("a", 3));
    REQUIRE(behind == sub2tc(u64, k, num(8)));
    REQUIRE(distance(element("a", 3), whole("a")) == num(12));
  }
  SECTION("a term taken from the address is kept")
  {
    const expr2tc m = symbol2tc(u64, "m");
    const expr2tc sum = add2tc(u64, element("a", 2), k);
    REQUIRE(
      distance(sub2tc(u64, sum, m), element("a", 2)) == sub2tc(u64, k, m));
    REQUIRE(
      distance(
        add2tc(u64, sub2tc(u64, element("a", 2), m), k), element("a", 2)) ==
      sub2tc(u64, k, m));
  }
  SECTION("a difference of pointers counts elements, not bytes")
  {
    const type2tc ptr = pointer_type2tc(s32);
    const expr2tc p = typecast2tc(ptr, address_of2tc(arr, symbol2tc(arr, "a")));
    const expr2tc elements = sub2tc(u64, p, symbol2tc(ptr, "q"));
    REQUIRE(is_nil_expr(distance(elements, whole("a"))));
  }
  SECTION("a step that wraps the address space")
  {
    const type2tc ptr = pointer_type2tc(s32);
    const expr2tc base =
      address_of2tc(s32, index2tc(s32, symbol2tc(arr, "a"), num(2)));
    const expr2tc back = add2tc(ptr, base, num(BigInt::power2(64) - 1));
    REQUIRE(distance(typecast2tc(u64, back), whole("a")) == num(4));
    const expr2tc elements = sub2tc(get_int64_type(), base, back)->simplify();
    REQUIRE(elements == gen_one(get_int64_type()));
    const expr2tc start = symbol2tc(ptr, "p");
    const expr2tc step = num(BigInt::power2(62) + 1);
    const expr2tc one = gen_one(get_int64_type());
    REQUIRE(add2tc(ptr, start, step)->simplify() == add2tc(ptr, start, one));
    REQUIRE(add2tc(ptr, step, start)->simplify() == add2tc(ptr, start, one));
  }
  SECTION("two objects have no constant distance")
  {
    REQUIRE(is_nil_expr(distance(add2tc(u64, element("a", 0), k), whole("b"))));
  }
  SECTION("a cast that drops address bits is not looked through")
  {
    const expr2tc low = typecast2tc(u64, typecast2tc(u32, element("a", 1)));
    REQUIRE(is_nil_expr(distance(add2tc(u64, element("a", 0), k), low)));
  }
}

#if 0
TEST_CASE("Division simplification: 0 / x = 0", "[arithmetic][div]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc div = div2tc(get_int_type(32), zero, x);
  const expr2tc result = div->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
}

TEST_CASE("Modulus simplification: 0 % x = 0", "[arithmetic][mod]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc expr = modulus2tc(get_int_type(32), zero, x);
  const expr2tc result = expr->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == 0);
}

TEST_CASE("Negation simplification: -(-x) = x", "[arithmetic][neg]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc neg_x = neg2tc(get_int_type(32), x);
  const expr2tc expr = neg2tc(get_int_type(32), neg_x);
  const expr2tc result = expr->simplify();
  REQUIRE(!is_nil_expr(result));
  REQUIRE(result == x);
}

TEST_CASE("Logical XOR: x ^ x = false", "[logical][xor]")
{
  const expr2tc x = symbol2tc(get_bool_type(), "x");
  const expr2tc expr = xor2tc(x, x);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}
TEST_CASE("Logical implies: true => false = false", "[logical][implies]")
{
  const expr2tc true_val = constant_bool2tc(true);
  const expr2tc false_val = constant_bool2tc(false);
  const expr2tc expr = implies2tc(true_val, false_val);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_bool2t(result));
  REQUIRE(to_constant_bool2t(result).value == false);
}
TEST_CASE("Bitwise XOR simplification: x ^ ~x = -1", "[bitwise][xor]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc not_x = bitnot2tc(get_int_type(32), x);
  const expr2tc expr = bitxor2tc(get_int_type(32), x, not_x);
  const expr2tc result = expr->simplify();
  REQUIRE(is_constant_int2t(result));
  REQUIRE(to_constant_int2t(result).value == -1);
}
TEST_CASE("Bitwise XOR simplification: x ^ -1 = ~x", "[bitwise][xor]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc minus_one = constant_int2tc(get_int_type(32), BigInt(-1));
  const expr2tc expr = bitxor2tc(get_int_type(32), x, minus_one);
  const expr2tc result = expr->simplify();
  REQUIRE(is_bitnot2t(result));
  REQUIRE(to_bitnot2t(result).value == x);
}
TEST_CASE("Logical shift right: x >>> 0 = x", "[bitwise][lshr]")
{
  const expr2tc x = symbol2tc(get_int_type(32), "x");
  const expr2tc zero = constant_int2tc(get_int_type(32), BigInt(0));
  const expr2tc expr = lshr2tc(get_int_type(32), x, zero);
  const expr2tc result = expr->simplify();
  REQUIRE(result == x);
}
#endif

TEST_CASE(
  "IEEE remainder folds a pair of constants exactly",
  "[arithmetic][ieee]")
{
  const expr2tc rm =
    constant_int2tc(get_int32_type(), BigInt(ieee_floatt::ROUND_TO_EVEN));
  auto from_double = [](double d) {
    ieee_floatt f(ieee_float_spect::double_precision());
    f.from_double(d);
    return constant_floatbv2tc(f);
  };
  auto from_float = [](float d) {
    ieee_floatt f(ieee_float_spect::single_precision());
    f.from_float(d);
    return constant_floatbv2tc(f);
  };
  auto rem = [&rm](const expr2tc &x, const expr2tc &y) {
    return ieee_rem2tc(x->type, x, y, rm)->simplify();
  };

  // 1.0 - 10 * 0.1 is 0.0 when rounded; the exact remainder is not zero.
  REQUIRE(rem(from_double(1.0), from_double(0.1)) == from_double(-0x1p-54));
  // A tie rounds the quotient to even: 5 = 2 * 2 + 1 and 7 = 4 * 2 - 1.
  REQUIRE(rem(from_double(5.0), from_double(2.0)) == from_double(1.0));
  REQUIRE(rem(from_double(7.0), from_double(2.0)) == from_double(-1.0));
  // A zero result keeps the dividend's sign.
  REQUIRE(rem(from_double(-6.0), from_double(3.0)) == from_double(-0.0));
  REQUIRE(rem(from_float(7.5f), from_float(2.0f)) == from_float(-0.5f));

  ieee_floatt quad(ieee_float_spect::quadruple_precision());
  quad.from_integer(BigInt(3));
  REQUIRE(
    is_nil_expr(rem(constant_floatbv2tc(quad), constant_floatbv2tc(quad))));
}

TEST_CASE(
  "A bitcast there and back folds for integers and known pointers",
  "[bitcast]")
{
  auto there_and_back = [](const type2tc &type, const expr2tc &e) {
    const type2tc via = is_pointer_type(e) ? get_uint_type(64)
                                           : get_int_type(e->type->get_width());
    return bitcast2tc(type, bitcast2tc(via, e))->simplify();
  };
  const type2tc int_ptr = pointer_type2tc(get_int32_type());
  const type2tc char_ptr = pointer_type2tc(get_int8_type());

  const expr2tc byte = symbol2tc(get_uint8_type(), "byte");
  REQUIRE(there_and_back(get_uint8_type(), byte) == byte);

  const expr2tc addr =
    address_of2tc(get_int32_type(), symbol2tc(get_int32_type(), "x"));
  REQUIRE(there_and_back(int_ptr, addr) == addr);
  REQUIRE(there_and_back(char_ptr, addr) == typecast2tc(char_ptr, addr));

  const expr2tc null = symbol2tc(int_ptr, "NULL");
  REQUIRE(there_and_back(int_ptr, null) == null);

  const expr2tc four = constant_int2tc(get_int64_type(), BigInt(4));
  const expr2tc inside = add2tc(int_ptr, addr, four);
  REQUIRE(there_and_back(int_ptr, inside) == inside);
  REQUIRE(is_nil_expr(there_and_back(int_ptr, add2tc(int_ptr, null, four))));

  REQUIRE(is_nil_expr(there_and_back(int_ptr, symbol2tc(int_ptr, "p"))));

  config.ansi_c.cheri = configt::ansi_ct::CHERI_HYBRID;
  REQUIRE(is_nil_expr(there_and_back(int_ptr, addr)));
  config.ansi_c.cheri = configt::ansi_ct::CHERI_OFF;
}
