#ifndef _ESBMC_PROP_SMT_SMT_SOLVER_H_
#define _ESBMC_PROP_SMT_SMT_SOLVER_H_

#include <optional>
#include <boost/multi_index/hashed_index.hpp>
#include <boost/multi_index/member.hpp>
#include <boost/multi_index/ordered_index.hpp>
#include <boost/multi_index_container.hpp>
#include <memory>
#include <set>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <solvers/prop/literal.h>
#include <solvers/prop/pointer_logic.h>
#include <solvers/smt/smt_result.h>
#include <irep2/irep2_utils.h>
#include <util/message/message.h>
#include <util/symtab/namespace.h>
#include <util/base/threeval.h>

/** @file smt_conv.h
 *  SMT conversion tools and utilities.
 *  smt_solver_baset is the base class for everything that attempts to convert
 * the contents of an SSA program into something else, generally SMT or SAT
 * based.
 *
 *  The class itself does various accounting and structuring of the conversion,
 *  however the challenge is that as we convert the SSA program into anything
 *  else, we must deal with the fact that expressions in ESBMC are somewhat
 *  bespoke, and don't follow any particular formalism or logic. Therefore
 *  a lot of translation has to occur to reduce it to the desired logic, a
 *  process that Kroening refers to in CBMC as 'Flattenning'.
 *
 *  The conceptual data flow is that an SSA program held by
 *  symex_target_equationt is converted into a series of boolean propositions
 *  in some kind of solver context, the handle to which are objects of class
 *  smt_ast. These are then asserted as appropriate (or conjoined or
 *  disjuncted), after which the solver may be asked whether the formula is
 *  or not. If it is, the value of symbols in the formula may be retrieved
 *  from the solver.
 *
 *  To do that, the user must allocate a solver converter object, which extends
 *  the class smt_solver_baset. Currently, create_solver() will do this, in the
 *  factory-pattern manner (ish). Each solver converter implements all the
 *  abstract methods of smt_solver_baset. When handed an expression to convert,
 *  smt_solver_baset deconstructs it into a series of function applications,
 * which it creates by calling various abstract methods implemented by the
 * converter (in particular mk_func_app).
 *
 *  The actual function applications are in smt_ast objects. Following the
 *  SMTLIB definition, these are basically a term.
 *
 *  In no particular order, the following expression translation problems exist
 *  and are solved at various layers:
 *
 *  For all solvers, the following problems are flattenned:
 *    * The C memory address space
 *    * Representation of pointer types
 *    * Casts
 *    * Byte operations on objects (extract/update)
 *    * FixedBV representation of floats
 *    * Unions -> something else
 *
 *  While these problems are supported by some SMT solvers, but are flattened
 *  in others (as SMT doesn't support these):
 *    * Bitvector integer overflow detection
 *    * Tuple representation (and arrays of them)
 *
 *  SAT solvers have the following aspects flattened:
 *    * Arrays (using Kroenings array decision procedure)
 *    * First order logic bitvector calculations to boolean formulas
 *    * Boolean formulas to CNF
 *
 *  If you find yourself having to make the SMT translation translate more than
 *  these things, ask yourself whether what you're doing is better handled at
 *  a different layer, such as symbolic execution. A nonexhaustive list of these
 *  include:
 *    * Anything involving pointer dereferencing at all
 *    * Anything that considers the control flow guard at any point
 *    * Pointer liveness or dynamic allocation consideration
 *
 *  A reasonable amount of SMT conversion complexity comes from the
 *  eccentricities of different solvers. This is a necessary part of working in
 *  the tar pit.
 *
 *  @see smt_solver_baset
 *  @see symex_target_equationt
 *  @see create_solver
 *  @see smt_solver_baset::mk_func_app
 */

// Forward dec.
class array_convt;
class fp_convt;
class ir_ieee_convt;
class smt_solver_baset;

/** The bit a byte update with a symbolic offset writes at, in bit-vector mode:
 *  the offset scaled to bits, in the width of the updated value. */
expr2tc byte_update_bit_offset(const byte_update2t &data);

/** Whether an object's lowest address sits in the most significant bits of its
 *  bit-vector encoding: true on a big-endian target, so the bit-vector reads
 *  as the object's bytes in memory order, as byte_extract assumes. */
bool lowest_address_high();

/** Lowest bit of the @p width bits at bit offset @p offset of a @p total bit
 *  object's bit-vector encoding. */
unsigned flattened_position(unsigned offset, unsigned width, unsigned total);

/** The @p width bits of a union member within the union's bits @p bits: those
 *  at the union's lowest address. */
expr2tc union_member_bits(const expr2tc &bits, unsigned width);

/** The @p bits wide bits of a union whose lowest-addressed bits hold
 *  @p member and whose other bits are those of @p rest. */
expr2tc union_bits_with_member(
  const expr2tc &rest,
  const expr2tc &member,
  unsigned bits);

/** A union member's bits @p member widened to the union's @p bits, as the
 *  bits at the union's lowest address; zero-extension is left to the caller. */
expr2tc union_bits_of_member(const expr2tc &member, unsigned bits);

/** The bits a union with2t writes through its member; nil for a zero-width
 *  member, which writes none. */
expr2tc union_with_member_bits(const with2t &with);
class ra_apit;

#include <solvers/smt/smt_array.h>
#include <solvers/smt/tuple/smt_tuple.h>
#include <solvers/smt/fp/fp_conv.h>

/** The base SMT-conversion class/interface.
 *  smt_solver_baset handles a number of decisions that must be made when
 *  deconstructing ESBMC expressions down into SMT representation. See
 *  smt_conv.h for more high level documentation of this.
 *
 *  The basic flow is thus: a class that can create SMT formula in some solver
 *  subclasses smt_solver_baset, implementing abstract methods, in particular
 *  mk_func_app. The rest of ESBMC then calls convert with an expression, and
 *  this class deconstructs it into a series of applications, as documented by
 *  the smt_func_kind enumeration. These are then created via mk_func_app or
 *  some more specific method calls. Boolean sorted ASTs are then asserted
 *  into the solver context.
 *
 *  The exact lifetime of smt asts here is currently undefined, unfortunately,
 *  although smt_solver_baset posesses a cache, so they generally have a
 * reference in there. This will probably be fixed in the future.
 *
 *  In theory this class supports pushing and popping of solver contexts,
 *  although of course that depends too on the subclass supporting it. However,
 *  this hasn't really been tested since everything here was rewritten from
 *  The Old Way, so don't trust it.
 *
 *  While mk_func_app is supposed to be the primary interface to making SMT
 *  function applications, in some cases we want to introduce some
 *  abstractions, and this becomes unweildy. Thus, tuple and array operations
 *  are performed via virtual function calls. By default, array operations are
 *  then passed through to mk_func_app, while tuples are decomposed into sets
 *  of variables which are then created through mk_func_app. If this isn't
 *  what a solver wants to happen, it can override this and handle that itself.
 *  The idea is that, in the manner of metaSMT, you can then compose a series
 *  of subclasses that perform the desired amount of flattening, and then work
 *  from there. (Some of this is still WIP though).
 *
 *  NB: the whole smt_asts-are-const situation needs to be resolved too.
 *
 *  @see smt_conv.h
 *  @see smt_func_kind */
class smt_solver_baset
{
public:
  /** Shorthand for a vector of smt_ast's */
  typedef std::vector<smt_astt> ast_vec;

  template <typename the_solver_ast>
  smt_astt new_solver_ast(the_solver_ast::solver_ast_type ast, smt_sortt sort)
  {
    return new the_solver_ast(this, ast, sort);
  }

  /** Primary constructor. After construction, smt_post_init must be called
   *  before the object is used as a solver converter.
   *
   *  @param _ns Namespace for looking up the type of certain symbols.
   *  @param _options Provide all the needed parameters to configure the solver.
   */
  smt_solver_baset(const namespacet &_ns, const optionst &_options);

  virtual ~smt_solver_baset();

  /** Post-constructor setup method. We must create various pieces of memory
   *  model data for tracking, however can't do it from the constructor because
   *  the solver converter itself won't have been initialized itself at that
   *  point. So, once it's ready, the solver converter should call this from
   *  it's constructor. */
  void smt_post_init();

  // The API that we provide to the rest of the world:
  /** @{
   *  @name External API to smt_solver_baset. */

  /** Push one context on the SMT assertion stack. */
  virtual void push_ctx();
  /** Pop one context on the SMT assertion stack. */
  virtual void pop_ctx();

  /** Whether a satisfiable result can be turned into a model. False for the
   *  subprocess SMT-LIB backends with no interactive model solver attached:
   *  they answer sat/unsat, but get() and l_get() have nothing to read. */
  virtual bool has_model() const
  {
    return true;
  }

  /** Main interface to SMT conversion.
   *  Takes one expression, and converts it into the underlying SMT solver,
   *  returning a single smt_ast that represents the converted expressions
   *  value. The lifetime of the returned pointer is currently undefined.
   *
   *  @param expr The expression to convert into the SMT solver
   *  @return The resulting handle to the SMT value. */
  smt_astt convert_ast(const expr2tc &expr);

  /** Convert a single node, assuming its operands are already in the cache.
   *  This is the per-node body of the conversion; convert_ast() drives it
   *  with an explicit-stack post-order walk so that deeply left-nested
   *  associative chains (e.g. a huge disjunction) don't recurse one C++
   *  frame per level and overflow the stack. The operand walk inside this
   *  body therefore hits the cache instead of recursing. */
  smt_astt convert_ast_node(const expr2tc &expr);
  smt_astt convert_bitnot(smt_astt a);

  /** Convert one of the two-operand IEEE arithmetic nodes (add/sub/mul/div/
   *  rem), which share an operand layout and differ only in the solver call
   *  they end up in. */
  smt_astt convert_ieee_arith_2op(const expr2tc &expr);

  /** Interface to specifig SMT conversion.
   *  Takes one expression, and converts it into the underlying SMT solver,
   *  depending on the type of the expression.
   *
   *  @param expr The expression to convert into the SMT solver
   *  @param type The expression's type
   *  @param args The expression's args
   *  @param ops The operations for each sort type
   *  @return The resulting handle to the SMT value. */
  smt_astt convert_ast(
    const expr2tc &expr,
    const type2tc &type,
    smt_astt const *args,
    struct expr_op_convert ops);

  smt_astt convert_assign(const expr2tc &expr);
  /** Bind the symbol on the left of an equality to its right-hand side
   *  without asserting anything: later conversions of the symbol yield the
   *  right-hand side, so only definitions something asserted depends on reach
   *  the solver. Falls back to convert_assign for aggregates or a symbol that
   *  was already converted. */
  void define(const expr2tc &expr);

  /** Convert @p expr and dump the resulting SMT AST in SMT format. Used by
   *  --ssa-smt-trace so callers outside the solver layer can request the
   *  dump without ever touching smt_astt. */
  void dump_expr(const expr2tc &expr);

  smt_astt make_n_ary_and(const ast_vec &v);
  smt_astt make_n_ary_or(const ast_vec &v);

  /** Assert the truth of an ast. Equivalent to the 'assert' directive in the
   *  SMTLIB language, this informs the solver that in the satisfying
   *  assignment it attempts to produce, the formula corresponding to the
   *  smt_ast argument must evaluate to true.
   *  @param a A handle to the formula that must be true. */
  void assert_ast(smt_astt a);
  /** The backend's half of assert_ast(). */
  virtual void assert_ast_in_solver(smt_astt a) = 0;

  /** Solve the formula given to the solver. The solver will attempt to produce
   *  a satisfying assignment for all of the variables / symbols used in the
   *  formula, where all the asserted sub-formula are true. Results are either
   *  unsat (the formula is inconsistent), sat (an assignment exists), or that
   *  an error occurred.
   *  @return Result code of the call to the solver. */
  virtual smt_resultt dec_solve() = 0;

  /** dec_solve, giving up with P_ERROR after @p ms milliseconds where the
   *  backend can limit one solve (Bitwuzla and Z3); others have no limit. */
  virtual smt_resultt dec_solve_within(unsigned ms)
  {
    (void)ms;
    return dec_solve();
  }

  /** Solve with each boolean ast in @p assumptions held true for this query
   *  only. Backends without support abort; check supports_assumptions(). */
  virtual smt_resultt dec_solve_assuming(const ast_vec &assumptions);
  /** After an UNSAT dec_solve_assuming: whether @p a was needed. */
  virtual bool is_unsat_assumption(smt_astt a);
  virtual bool supports_assumptions() const
  {
    return false;
  }

  void pre_solve();
  /** Closes the pointers made from integers over the objects registered so
   *  far. pre_solve() does it; doing it once ahead of several solves in nested
   *  contexts lets them share the constraints. */
  void close_int_to_ptr();

  /** Convert @p expr, laying out the objects it first registers lazily:
   *  their non-overlap constraints wait for assert_overlapping_layouts(). An
   *  object a sliced step registers is mostly observed only through
   *  int-to-pointer casts, so a model rarely overlaps it and most of those
   *  quadratic constraints are never asserted (#10796). */
  void convert_laid_out_lazily(const expr2tc &expr);
  /** Assert the deferred non-overlap constraints the current model violates
   *  and every range held back.
   *  @return Whether any was asserted, i.e. whether to solve again. */
  bool assert_overlapping_layouts();

  /** Get the satisfying assignment using the type.
   *  @param expr Variable to get the value of. Must be a symbol expression.
   *  @return Explicit assigned value of expr in the solver. May be nil, in
   *          which case the solver did not assign a value to it for some
   *          reason. */
  virtual expr2tc get_by_type(const expr2tc &expr);

  /** Get the satisfying assignment using the ast.
   *  @param a Variable to get the value of.
   *  @param type The variable type.
   *  @return Explicit assigned value of expr in the solver. May be nil, in
   *          which case the solver did not assign a value to it for some
   *          reason. */
  virtual expr2tc get_by_ast(const type2tc &type, smt_astt a);

  /** Resolve @p expr's model value through its converted AST. Unlike
   *  get_by_type, the struct/pointer case goes through the AST-based
   *  tuple getter, so @p expr need not be a symbol (it may be a member /
   *  index access). Lets external callers fetch aggregate values without
   *  ever naming smt_astt. */
  expr2tc get_by_ast(const expr2tc &expr);

  /** Builds the bitvector based on the value retrieved from the solver.
   *  @param type the type (fixedbv or (un)signedbv),
   *  @param value the value retrieved from the solver.
   *  @return Expression representation of a's value */
  expr2tc get_by_value(const type2tc &type, BigInt value);

  /** Extract the assignment to a rational/real value from the SMT solvers
   * model. Used in integer/real arithmetic mode to get floating point values.
   *  @param a The AST whose value we wish to know.
   *  @param numerator Output parameter for the numerator of the rational.
   *  @param denominator Output parameter for the denominator of the rational.
   *  @return True if the rational value was successfully extracted, false
   * otherwise. */
  virtual bool get_rational(smt_astt a, BigInt &numerator, BigInt &denominator)
  {
    // Default implementation returns false - solver-specific implementations
    // should override this
    (void)a;
    (void)numerator;
    (void)denominator;
    return false;
  }
  /** Fetch a satisfying assignment from the solver. If a previous call to
   *  dec_solve returned satisfiable, then the solver has a set of assignments
   *  to symbols / variables used in the formula. This method retrieves the
   *  value of a symbol, and formats it into an ESBMC expression.
   *  @param expr Variable to get the value of. Must be a symbol expression.
   *  @return Explicit assigned value of expr in the solver. May be nil, in
   *          which case the solver did not assign a value to it for some
   *          reason. */
  /** get()'s index_id case: read one element out of the solver's array
   *  model rather than materialising the whole array. Nullopt where the
   *  case falls through to get()'s generic tail. */
  std::optional<expr2tc> get_index_value(const expr2tc &expr, expr2tc &res);
  /** get_index_value(), returning the element it read from the model, if any,
   *  rather than leaving it in @p res for get()'s generic tail. */
  std::optional<expr2tc> get_index(const expr2tc &expr, expr2tc &res);

  virtual expr2tc get(const expr2tc &expr);

  /** Whether the encoding gave @p expr a term a model can be read through. A
   *  symbol is a leaf: converting one only declares it. */
  bool has_term(const expr2tc &expr);
  /** The term of @p expr, of the encoded struct or pointer it is a part of
   *  projected to that part, or of the array it is a struct, pointer or
   *  infinite row of selected at its index; null where none exists. Builds no
   *  constraint. */
  smt_astt term_of(const expr2tc &expr);
  /** term_of() for a row of an infinite array of arrays; null otherwise. */
  smt_astt infinite_array_row_term(const index2t &index);
  /** term_of() for a struct or pointer in an array. */
  smt_astt tuple_element_term(const expr2tc &expr);
  /** The model value of @p expr, computed from the values of its operands
   *  where it has no term, so that reading it builds no new formula. */
  expr2tc value_of(const expr2tc &expr);
  /** The value of @p type whose object representation is @p bits, a binary
   *  string with the most significant bit first. */
  expr2tc value_from_bits(const type2tc &type, const std::string &bits);
  /** The pointer of @p type whose address in the model is @p address. */
  expr2tc pointer_at_address(const type2tc &type, const BigInt &address);

  /** Solver name fetcher. Returns a string naming the solver being used, and
   *  potentially it's version, if available.
   *  @return The name of the solver this smt_solver_baset uses. */
  virtual const std::string solver_text() = 0;

  /** Fetch the value of a boolean sorted smt_ast. (The 'l' is for literal, and
   *  is historic). Returns a three valued result, of true, false, or
   *  unassigned.
   *  @param a The boolean sorted ast to fetch the value of.
   *  @return A three-valued return val, of the assignment to a. */
  virtual tvt l_get(smt_astt a);

  /** Fetch the value of a boolean expression from the current model. */
  tvt l_get(const expr2tc &expr);

  /** @} */

  /** @{
   *  @name Internal conversion API between smt_solver_baset and solver
   * converter */

  virtual smt_astt mk_add(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvadd(smt_astt a, smt_astt b);
  virtual smt_astt mk_sub(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvsub(smt_astt a, smt_astt b);
  virtual smt_astt mk_mul(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvmul(smt_astt a, smt_astt b);
  virtual smt_astt mk_mod(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvsmod(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvumod(smt_astt a, smt_astt b);
  virtual smt_astt mk_div(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvsdiv(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvudiv(smt_astt a, smt_astt b);
  virtual smt_astt mk_shl(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvshl(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvashr(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvlshr(smt_astt a, smt_astt b);
  virtual smt_astt mk_neg(smt_astt a);
  virtual smt_astt mk_bvneg(smt_astt a);
  virtual smt_astt mk_bvnot(smt_astt a);
  virtual smt_astt mk_bvxor(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvor(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvand(smt_astt a, smt_astt b);
  virtual smt_astt mk_implies(smt_astt a, smt_astt b);
  virtual smt_astt mk_xor(smt_astt a, smt_astt b);
  virtual smt_astt mk_or(smt_astt a, smt_astt b);
  virtual smt_astt mk_and(smt_astt a, smt_astt b);
  virtual smt_astt mk_not(smt_astt a);
  virtual smt_astt mk_lt(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvult(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvslt(smt_astt a, smt_astt b);
  virtual smt_astt mk_gt(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvugt(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvsgt(smt_astt a, smt_astt b);
  virtual smt_astt mk_le(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvule(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvsle(smt_astt a, smt_astt b);
  virtual smt_astt mk_ge(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvuge(smt_astt a, smt_astt b);
  virtual smt_astt mk_bvsge(smt_astt a, smt_astt b);
  virtual smt_astt mk_eq(smt_astt a, smt_astt b);
  virtual smt_astt mk_neq(smt_astt a, smt_astt b);
  virtual smt_astt mk_store(smt_astt a, smt_astt b, smt_astt c);
  virtual smt_astt mk_select(smt_astt a, smt_astt b);
  virtual smt_astt mk_real2int(smt_astt a);
  virtual smt_astt mk_int2real(smt_astt a);
  virtual smt_astt mk_isint(smt_astt a);
  /** Whether mk_array_lambda is implemented. */
  virtual bool has_native_lambdas() const
  {
    return false;
  }
  /** The array of sort @p sort with @p body at each index @p index, a symbol.
   */
  virtual smt_astt
  mk_array_lambda(smt_astt index, smt_astt body, smt_sortt sort)
  {
    (void)index;
    (void)body;
    (void)sort;
    abort();
  }
  virtual smt_astt
  mk_quantifier(bool is_forall, std::vector<smt_astt> lhs, smt_astt rhs)
  {
    (void)is_forall;
    (void)lhs;
    (void)rhs;
    abort();
  }

  smt_astt convert_concat_int_mode(
    smt_astt left_ast,
    smt_astt right_ast,
    const expr2tc &expr);

  smt_astt convert_extract(const extract2t &ex);

  /** Create an integer or SBV/UBV sort */
  smt_sortt mk_int_bv_sort(std::size_t width)
  {
    if (int_encoding)
      return mk_int_sort();

    if (width == 0)
      width = 1;

    return mk_bv_sort(width);
  }

  /** Create an real or floating-point/fixed-point sort */
  smt_sortt mk_real_fp_sort(std::size_t ew, std::size_t sw)
  {
    if (int_encoding)
      return mk_real_sort();

    if (config.ansi_c.use_fixed_for_float)
      return mk_fbv_sort(ew + sw);

    return fp_api->mk_fpbv_sort(ew, sw);
  }

  /** Create a bool sort */
  virtual smt_sortt mk_bool_sort();

  /** Create a real sort */
  virtual smt_sortt mk_real_sort();

  /** Create a int sort */
  virtual smt_sortt mk_int_sort();

  /** Create a bv sort */
  virtual smt_sortt mk_bv_sort(std::size_t width);

  /** Create a fixed-point sort */
  virtual smt_sortt mk_fbv_sort(std::size_t width);

  /** Create a floating-point sort, using bitvectors */
  virtual smt_sortt mk_bvfp_sort(std::size_t ew, std::size_t sw);

  /** Create a floating-point rounding mode sort, using bitvectors */
  virtual smt_sortt mk_bvfp_rm_sort();

  /** Create an array sort */
  virtual smt_sortt mk_array_sort(smt_sortt domain, smt_sortt range);

  /** Create an integer smt_ast. That is, an integer in QF_AUFLIRA, rather than
   *  a bitvector.
   *  @param theint BigInt representation of the number to create.
   *  @return The newly created terminal smt_ast of this integer. */
  virtual smt_astt mk_smt_int(const BigInt &theint) = 0;

  /** Create a real in a smt_ast.
   *  @param str String representation of the real, to be parsed by the solver.
   *         Tends to be one integer divided ('/') by another. After inspecting
   *         all other options, there are none that are good, this is a
   *         legitimate use of strings.
   *  @return An SMT AST representing this real value.
   *
   *  No backend is required to return a distinct smt_ast * per call: a
   *  backend that memoises real constants by value (a natural
   *  optimisation) is free to hand back the same pointer for repeated
   *  calls with the same str. Do not key identity-sensitive metadata
   *  (e.g. AST-pointer-keyed side-channel maps) directly on the result of
   *  this call unless the value is known to be one this call site
   *  exclusively owns; mint a fresh symbol (mk_fresh) and constrain it
   *  equal to the desired real value instead. */
  virtual smt_astt mk_smt_real(const std::string &str) = 0;

  // Returns SMT AST representing real zero
  smt_astt get_zero_real();
  // Returns SMT AST representing double precision minimum normal value
  // (2^-1022)
  smt_astt get_double_min_normal();
  // Returns SMT AST representing double precision minimum subnormal value
  // (2^-1074)
  smt_astt get_double_min_subnormal();
  // Returns SMT AST representing double precision maximum normal value
  // (~1.7976931348623157e+308)
  smt_astt get_double_max_normal();
  // Returns SMT AST representing single precision minimum normal value (2^-126)
  smt_astt get_single_min_normal();
  // Returns SMT AST representing single precision minimum subnormal value
  // (2^-149)
  smt_astt get_single_min_subnormal();
  // Returns SMT AST representing single precision maximum normal value
  // (~3.4028234663852886e+38)
  smt_astt get_single_max_normal();
  // Under --ir-ieee, returns real zero when r lies in the region that
  // rounds to zero under the selected rounding mode; otherwise returns r
  // unchanged. This models only the zero/nonzero underflow boundary:
  // signed zero and subnormal-grid quantization are not represented.
  // Returns r unchanged for unsupported float formats.
  smt_astt mk_subnormal_flush(
    smt_astt r,
    const floatbv_type2t &fbv_type,
    const expr2tc &rounding_mode);

  // Returns SMT AST for the integer-encoding sentinel for double +∞:
  // max_normal+1
  smt_astt get_double_inf_sentinel();
  // Returns SMT AST for the double precision relative error bound under
  // round-to-nearest: half machine epsilon = 2^-53 ~ 1.11e-16
  smt_astt get_double_eps_rel();
  // Returns SMT AST for the single precision relative error bound under
  // round-to-nearest: half machine epsilon = 2^-24 ~ 5.96e-08
  smt_astt get_single_eps_rel();
  // Returns SMT AST for the double precision directional error bound under
  // round-toward-+inf: full machine epsilon = 2^-52 ~ 2.22e-16
  smt_astt get_double_eps_up();
  // Returns SMT AST for the single precision directional error bound under
  // round-toward-+inf: full machine epsilon = 2^-23 ~ 1.19e-07
  smt_astt get_single_eps_up();

  /** Create a bitvector.
   *  @param theint Integer representation of the bitvector. Any excess bits
   *         in the stored integer should be ignored.
   *  @param w Width, in bits, of the bitvector to create.
   *  @return The newly created terminal smt_ast of this bitvector. */
  virtual smt_astt mk_smt_bv(const BigInt &theint, std::size_t w)
  {
    return mk_smt_bv(theint, mk_int_bv_sort(w));
  }

  /** Create a bitvector.
   *  @param s the sort.
   *  @param theint Integer representation of the bitvector. Any excess bits
   *         in the stored integer should be ignored.
   *  @return The newly created terminal smt_ast of this bitvector. */
  virtual smt_astt mk_smt_bv(const BigInt &theint, smt_sortt s) = 0;

  /** Create a boolean.
   *  @param val Whether to create a true or false boolean.
   *  @return The newly created terminal smt_ast of this boolean. */
  virtual smt_astt mk_smt_bool(bool val) = 0;

  /** Create a symbol / variable. These correspond to renamed SSA variables in
   *  the SSA program, although any other names can be used too, so long as they
   *  don't conflict with anything else.
   *  @param name Textual name of the symbol to create.
   *  @param s The sort of the symbol we're creating.
   *  @param The newly created terminal smt_ast of this symbol. */
  virtual smt_astt mk_smt_symbol(const std::string &name, smt_sortt s) = 0;

  /** Apply an uninterpreted function. Declares (or reuses) a solver function
   *  symbol named @p name whose domain is the sorts of @p args and whose range
   *  is @p rangesort, then applies it to @p args. Every application sharing
   *  @p name resolves to the same declaration, so the solver enforces
   *  functional congruence (equal arguments imply an equal result) natively.
   *
   *  The default implementation Ackermannises the application (a fresh symbol
   *  plus congruence assumptions against earlier applications of the same name)
   *  for backends without native uninterpreted-function support. Solvers that
   *  expose UFs override this to declare and apply them directly.
   *  @param name Stable (mangled) name of the function symbol.
   *  @param args The already-converted argument asts.
   *  @param rangesort The sort of the function's result.
   *  @return The ast denoting name(args). */
  virtual smt_astt mk_smt_uninterpreted_function(
    const std::string &name,
    const std::vector<smt_astt> &args,
    smt_sortt rangesort);

  /** Create an 'extract' func app. Since we can't currently
   *  encode integer constants as function arguments without serious faff,
   *  this can't be performed via the medium of mk_func_app. Hence, this api
   *  call.
   *  @param a The source piece of ast to extract a value from.
   *  @param high The topmost bit to select from the source, down to low.
   *  @param low The lowest bit to select from the source. */
  virtual smt_astt
  mk_extract(smt_astt a, unsigned int high, unsigned int low) = 0;

  /** Given a signed, upwards cast, extends the sign of the given AST to the
   *  desired length.
   *  @param a The bitvector to upcast.
   *  @param topwidth The number of bits to extend the input by
   *  @return A bitvector with topwidth more bits, of the appropriate sign. */
  virtual smt_astt mk_sign_ext(smt_astt a, unsigned int topwidth) = 0;

  /** Identical to mk_sign_ext, but extends AST with zeros */
  virtual smt_astt mk_zero_ext(smt_astt a, unsigned int topwidth) = 0;

  /** Concatenate two smt expressions
   * @param a the first part of the concatenation
   * @param b the second part of the concatenation
   * @return the concatenation of a and b */
  virtual smt_astt mk_concat(smt_astt a, smt_astt b) = 0;

  /** Create an ite operation
   * @param cond the ite condition
   * @param t the true case
   * @param f the false case
   * @return an ite expression */
  virtual smt_astt mk_ite(smt_astt cond, smt_astt t, smt_astt f) = 0;

  /** Extract the assignment to a boolean variable from the SMT solver's model.
   *  @param a The AST whose value we wish to know.
   *  @return a's value, or tvt::TV_UNKNOWN when the solver cannot reduce it to
   *          a ground boolean. That is an expected outcome for terms that still
   *          contain a quantifier: callers must not invent a value for it. */
  virtual tvt get_bool(smt_astt a) = 0;

  /** Extract the assignment to a bitvector from the SMT solver's model.
   *  @param a The AST whose value we wish to know.
   *  @param is_signed whether the bitvector is signed
   *  @return Expression representation of a's value */
  virtual BigInt get_bv(smt_astt a, bool is_signed) = 0;

  /** Whether the model reduces a bitvector AST to a numeral. A term that still
   *  contains a quantifier does not (see #12547). */
  virtual bool has_bv_value(smt_astt)
  {
    return true;
  }

  /** Reduction or: equals bit0 iff all bits are 0
   * @param op the expr to be reduced
   * @return reduced op
   */
  smt_astt mk_bvredor(smt_astt op);

  /** Reduction and: equals bit1 iff all bits are 1
   * @param op the expr to be reduced
   * @return reduced op
   */
  smt_astt mk_bvredand(smt_astt op);

  /** @} */

  /** @{
   *  @name Integer overflow solver-converter API. */

  /** Detect integer arithmetic overflows. Takes an expression that is one of
   *  add / sub / mul / div / modulus / shl, and evaluates whether its
   *  operation applied to its operands will result in an integer overflow or
   *  underflow.
   *  @param expr Expression to test for arithmetic overflows in.
   *  @return Boolean valued AST representing whether an overflow occurs. */
  virtual smt_astt overflow_arith(const expr2tc &expr);

  /** Bit-vector overflow of @p value << @p amount, encoded at the width of
   *  @p value (#9223).
   *  @return Boolean valued AST, true when a significant bit is shifted out. */
  smt_astt overflow_shl_bv(const expr2tc &value, const expr2tc &amount);

  /** Detect integer overflows in a cast. Takes a typecast2tc as an argument,
   *  and if it causes a decrease in integer width, then encodes a test that
   *  the dropped bits are never significant / used.
   *  @param expr Cast to test for dropped / overflowed data in.
   *  @return Boolean valued AST representing whether an overflow occurs. */
  virtual smt_astt overflow_cast(const expr2tc &expr);

  /** Detects integer overflows in negation. This only tests for the case where
   *  MIN_INT is being negated, in which case there is no positive
   *  representation of that number, and an overflow occurs. Evaluates to true
   *  if that can occur in the operand.
   *  @param expr A neg2tc to test for overflows in.
   *  @return Boolean valued AST representing whether an overflow occurs. */
  virtual smt_astt overflow_neg(const expr2tc &expr);

  /** Applies IEEE 754 floating-point semantics to a real arithmetic result.
   *  Handles overflow, underflow, and subnormal number behaviors that are
   *  missing when using integer/real encoding for floating-point operations.
   *  Supports both IEEE 754 single precision (32-bit: 8 exponent, 23 fraction)
   *  and double precision (64-bit: 11 exponent, 52 fraction) formats.
   *  For double precision: overflow to ±1.798e+308, underflow below 4.941e-324,
   *  subnormal range [4.941e-324, 2.225e-308). For single precision: overflow
   *  to ±3.403e+38, underflow below 1.401e-45, subnormal range
   * [1.401e-45, 1.175e-38). Other formats return the original result unchanged.
   *  Under --ir-ieee, when rounding_mode is a concrete round-to-nearest
   * constant (ROUND_TO_EVEN == 0), a tight symmetric epsilon enclosure is
   * asserted. For symbolic or directed rounding modes the function falls back
   * to a weak unconstrained enclosure (sound but imprecise); tight directed
   * bounds are deferred to a future PR.
   *  @param real_result The result of exact real arithmetic operation
   *  @param fbv_type The floating-point type information (exponent/fraction
   * bits)
   *  @param operand_zero_check Optional boolean AST for special zero handling
   *         (e.g., multiplication where either operand is zero should yield
   * zero regardless of the other operand, even if it would cause underflow)
   *  @param rounding_mode The rounding mode expr2tc from the IR operation node;
   *         typically a constant_int2t or the __ESBMC_rounding_mode symbol.
   *  @return SMT AST representing the result with IEEE 754 semantics applied */
  virtual smt_astt apply_ieee754_semantics(
    smt_astt real_result,
    const floatbv_type2t &fbv_type,
    smt_astt operand_zero_check = nullptr,
    const expr2tc &rounding_mode = expr2tc());

  /** Method to dump the SMT formula */
  virtual std::string dump_smt();

  /** Method to print the SMT model */
  virtual void print_model();

  /** @} */

  /** @{
   *  @name Array operations solver-converter API. */

  /** High level index expression conversion. Deals with several annoying
   *  corner cases that must be addressed, such as flattening multidimensional
   *  arrays into one domain sort, or turning bool arrays into bit arrays.
   *  XXX, why is this virtual?
   *  @param expr An index2tc expression to convert to an SMT AST.
   *  @return An AST representing the index operation in the expression. */
  virtual smt_astt convert_array_index(const expr2tc &expr);

  /** Partner method to convert_array_index, for stores.
   *  XXX, why is this virtual?
   *  @param expr with2tc operation to convert to SMT.
   *  @return AST representing the result of evaluating expr. */
  virtual smt_astt convert_array_store(const expr2tc &expr);

  /** @} */

  /** @{
   *  @name Internal foo. */

  /** Create a free variable with the given sort, and a unique name, with the
   *  prefix given in 'tag' */
  virtual smt_astt
  mk_fresh(smt_sortt s, const std::string &tag, smt_sortt st = nullptr);
  /** Create a previously un-used variable name with the prefix given in tag */
  std::string mk_fresh_name(const std::string &tag);

  void renumber_symbol_address(
    const expr2tc &guard,
    const expr2tc &addr_symbol,
    const expr2tc &new_size);

  /** Convert a type2tc into an smt_sort. This dispatches control to the
   *  appropriate method in the subclassing solver converter for type
   *  conversion */
  smt_sortt convert_sort(const type2tc &type);
  /** Convert a terminal expression into an SMT AST. This dispatches control to
   *  the appropriate method in the subclassing solver converter for the
   * terminal conversion */
  smt_astt convert_terminal(const expr2tc &expr);
  /** Constrain a nondet float symbol under --ir to values a float can hold. */
  void assert_nondet_float_representable(smt_astt sym_ast, const type2tc &type);
  /** Constrain a nondet unsigned symbol under --ir to [0, 2^width). */
  void assert_nondet_unsigned_range(smt_astt sym_ast, const type2tc &type);
  /** Bound the elements of a small nondet char/short array under --ir. */
  void assert_nondet_array_range(
    smt_astt arr_ast,
    const std::string &name,
    const type2tc &type);

  /** Flatten pointer arithmetic. When faced with an addition or subtraction
   *  between a pointer and some integer or other pointer, perform whatever
   *  multiplications or casting is required to honor the C semantics of
   *  pointer arith. */
  smt_astt convert_pointer_arith(const expr2tc &expr, const type2tc &t);
  /** The quotient of a signed byte difference by an element size, truncated
   *  toward zero. A size of 2^k is an arithmetic shift of the difference,
   *  biased by 2^k - 1 when negative since the shift rounds toward -inf;
   *  k < width - 1 keeps the divisor positive when read signed. */
  smt_astt divide_by_element_size(const expr2tc &diff, const expr2tc &size);
  /** Compare two pointers. This attempts to optimize cases where we can avoid
   *  comparing the integer representation of a pointer, as that's hugely
   *  inefficient sometimes (and gets bitblasted).
   *  @param expr First pointer to compare
   *  @param expr2 Second pointer to compare
   *  @param templ_expr The comparision expression -- this method will look at
   *         the kind of comparison being performed, and make an appropriate
   *         decision.
   *  @return Boolean valued AST as appropriate to the requested comparision */
  smt_astt convert_ptr_cmp(
    const expr2tc &expr,
    const expr2tc &expr2,
    const expr2tc &templ_expr);

  /** Pointer equality: equal (object, offset), or, for a pointer made from an
   *  integer outside every object, the same address (#10905). */
  smt_astt convert_ptr_eq(const expr2tc &side1, const expr2tc &side2);
  /** Equality of two converted operands, by pointer, floating-point or bit
   *  pattern as their types require. */
  smt_astt convert_eq(
    const expr2tc &side1,
    const expr2tc &side2,
    smt_astt a1,
    smt_astt a2);
  /** Take the address of some kind of expression. This will abort if the given
   *  expression isn't based on some symbol in some way. (i.e., you can't take
   *  the address of an addition, but you can take the address of a member of
   *  a struct, for example). */
  smt_astt convert_addr_of(const expr2tc &expr);
  /** Handle union/struct based corner cases for member2tc expressions */
  smt_astt convert_member(const expr2tc &expr);
  /** Convert an identifier to a pointer. When given the name of a variable
   *  that we want to take the address of, this inspects our current tracking
   *  of addresses / variables, and returns a pointer for the given symbol.
   *  If it hasn't had its address taken before, it performs any computations or
   *  address space juggling required to make a new pointer.
   *  @param expr The symbol2tc expression of this symbol.
   *  @param sym The textual representation of this symbol.
   *  @param object Optionally a pointer to the symbol in the context.
   *  @return A pointer-typed AST representing the address of this symbol. */
  smt_astt convert_identifier_pointer(
    const expr2tc &expr,
    const std::string &sym,
    const symbolt *object);

  /** @param may_be_freed The object is heap-allocated: once freed it stops
   *  keeping later objects off its addresses. */
  smt_astt init_pointer_obj(
    unsigned int obj_num,
    const expr2tc &size,
    const symbolt *object,
    bool may_be_freed);

  /** Checks for equality with NaN representation. */
  smt_astt convert_is_nan(const expr2tc &expr);
  /** Checks for equality with inf representation. */
  smt_astt convert_is_inf(const expr2tc &expr);
  /** Checks for equality with normal representation. */
  smt_astt convert_is_normal(const expr2tc &expr);
  /** Checks for equality with finite representation. */
  smt_astt convert_is_finite(const expr2tc &expr);
  /** Converts signbit representation. */
  smt_astt convert_signbit(const expr2tc &expr);
  /** Converts popcount representation. */
  smt_astt convert_popcount(const expr2tc &expr);
  /** Converts bswap representation. */
  smt_astt convert_bswap(const expr2tc &expr);
  /** Converts rounding mode for ieee fp operations. */
  smt_astt convert_rounding_mode(const expr2tc &expr);
  /** Convert a byte_extract2tc, pulling a byte from the byte representation
   *  of some piece of data. */
  smt_astt convert_byte_extract(const expr2tc &expr);
  /* Integer mode byte extraction helper functions */
  struct pointer_address_bytest
  {
    std::vector<smt_astt> bytes;
    unsigned int level = 0;
  };
  /** The bytes of the Int address of @p ptr, @p width bits wide, which the
   *  address is constrained to be the sum of. */
  const pointer_address_bytest &
  pointer_address_bytes_of(const expr2tc &ptr, unsigned width);
  smt_astt convert_byte_extract_int_mode(
    const byte_extract2t &data,
    expr2tc source,
    expr2tc offs,
    unsigned int src_width);
  /* Bit-vector mode byte extraction helper functions */
  smt_astt convert_byte_extract_bv_mode(
    const byte_extract2t &data,
    expr2tc source,
    expr2tc offs,
    unsigned int src_width);
  /* Helper function for integer arithmetic right shift simulation */
  expr2tc create_int_right_shift(expr2tc source, expr2tc shift_amount);
  /** Convert a byte_update2tc, inserting a byte into the byte representation
   *  of some piece of data. */
  smt_astt convert_byte_update(const expr2tc &expr);
  /** Convert a byte_update2tc in integer arithmetic mode, handling both
   *  constant and non-constant offsets with proper type preservation. */
  smt_astt convert_byte_update_int_mode(const byte_update2t &data);
  /** Convert a byte_update2tc with offset in integer mode,
   *  using conditional expressions for all possible byte positions. */
  expr2tc convert_byte_update_int_mode_expr(
    const byte_update2t &data,
    expr2tc source,
    expr2tc offs,
    expr2tc update_value,
    unsigned int src_width);
  /** Convert a byte_update2tc using bitvector operations, preserving
   *  the original bitvector-based implementation. */
  smt_astt convert_byte_update_bv_mode(const byte_update2t &data);
  smt_astt convert_byte_update_as_bits(const byte_update2t &data);
  /** Convert a bitcast2tc, converting an expr to its bit representation. */
  smt_astt convert_bitcast(const expr2tc &expr);
  /** The pointer, floating-point and struct legs of convert_bitcast, split
   *  out so the dispatcher stays readable. Each returns null when it does not
   *  apply. */
  smt_astt convert_pointer_bitcast(const expr2tc &from, const type2tc &to_type);
  smt_astt convert_bitcast_to_fp(const expr2tc &from, const type2tc &to_type);
  smt_astt convert_fp_to_bits(const expr2tc &from);
  smt_astt
  convert_bitcast_to_struct(const expr2tc &from, const type2tc &to_type);
  smt_astt
  convert_int_mode_bitcast_to_bv(const expr2tc &from, const type2tc &to_type);
  smt_astt int_mode_fp_bits(const expr2tc &from);
  smt_astt int_mode_fp_from_bits(expr2tc from, const floatbv_type2t &type);

  /** Under --ir-ieee, record the float constant `c` (not -0.0, NaN or
   *  infinite), converted to `value`, so that bits equal to its bits read as
   *  `value`. */
  void int_mode_note_fp_constant(smt_astt value, const ieee_floatt &c);
  smt_astt
  int_mode_fresh_fp_bits(smt_astt fp, smt_astt nan, const floatbv_type2t &type);
  /** The boolean that the unsigned integer `bits` of a float of `type` is the
   *  encoding of a NaN. */
  smt_astt int_mode_bits_are_nan(smt_astt bits, const floatbv_type2t &type);
  /** Flatten a pointer to the machine representation a bitcast reinterprets,
   *  and rebuild it from one; see the comment on the definitions in
   *  smt_bitcast.cpp. */
  smt_astt encode_pointer_repr(const expr2tc &ptr, const type2tc &to_type);
  smt_astt decode_pointer_repr(const expr2tc &repr, const type2tc &to_type);
  /** True when @p ptr_type's representation occupies @p bv_type exactly, so
   *  the bits read back are the bits that were written. */
  bool pointer_repr_applies(const type2tc &ptr_type, const type2tc &bv_type);
  /** Convert the given expr to AST, then assert that AST */
  void assert_expr(const expr2tc &e);
  /** Under the abstract-nonlinear option, @p expr -- a product, quotient or
   *  remainder of two non-constant integers -- as an uninterpreted function of
   *  its operands; null for any other expression or without the
   *  option. Unsatisfiability of the result carries over to the exact formula,
   *  satisfiability does not. */
  smt_astt abstract_nonlinear(const expr2tc &expr);
  /** Whether abstract_nonlinear replaced a quotient or a remainder. */
  bool abstracted_division = false;

  /** Record every division's operand pair in @p expr, recursively.
   *  convert_modulus lowers a remainder compositionally only when its
   *  operands appear here; unconditional lowering costs 3-5x on
   *  rem-heavy proofs. */
  void note_division_operands(
    const expr2tc &expr,
    std::unordered_set<const expr2t *> &seen);
  /** Encode a remainder: compositional via the matching division when
   *  one exists in the formula, the solver's rem primitive otherwise. */
  smt_astt convert_modulus(const modulus2t &m, smt_astt a, smt_astt b);
  /** C's / and % of signed @p type on Int-sorted operands, from the
   *  solver's Euclidean div/mod (#8662). */
  smt_astt mk_truncated_div(const type2tc &type, smt_astt a, smt_astt b);
  smt_astt mk_truncated_rem(const type2tc &type, smt_astt a, smt_astt b);
  /** Convert constant_array2tc's and constant_array_of2tc's */
  smt_astt array_create(const expr2tc &expr);

  /** Initialize tracking data for the address space records. This also sets
   *  up the symbols / addresses of 'NULL', '0', and the invalid pointer */
  void init_addr_space_array();
  /** Stores handle for the tuple interface. */
  void set_tuple_iface(tuple_iface *iface);
  /** Stores handle for the array interface. */
  void set_array_iface(array_iface *iface);
  /** Stores handle for the floating-point interface. */
  void set_fp_conv(fp_convt *iface);
  /** As above, for an interface built for this solver, which it then owns. */
  void set_tuple_iface(std::unique_ptr<tuple_iface> iface);
  void set_array_iface(std::unique_ptr<array_convt> iface);
  void set_fp_conv(std::unique_ptr<fp_convt> iface);
  /** Stores handle for the real-arithmetic/enclosure interface. */
  void set_ra_conv(ra_apit *iface);

  void bump_addrspace_array(unsigned int idx, const expr2tc &val);
  /** The current version of the address-allocation record arrays. */
  unsigned int cur_addrspace() const;
  /** The start (@p member 0) or end (1) address of object @p obj in
   *  address-space version @p version. */
  expr2tc
  addrspace_read(unsigned int version, unsigned int member, const expr2tc &obj);
  /** A store bump_addrspace_array() made: the version it defines, the slot,
   *  its range, the context level it was made at, and the one its equations
   *  were asserted at, if they have been. */
  struct addrspace_storet
  {
    unsigned int version;
    unsigned int idx;
    expr2tc range;
    unsigned int level;
    std::optional<unsigned int> asserted_at;
  };
  /** The stores, asserted only once a version they define is read, so a
   *  formula that never reads an address keeps no arrays (#9785). */
  std::vector<addrspace_storet> addrspace_stores;
  void assert_addrspace_stores(unsigned int version);
  bool eager_addrspace() const;
  /** Whether the deferred stores go to one array of ranges rather than a
   *  start and an end array; fixed by the first read. */
  std::optional<bool> tuple_addrspace;
  /** init_addr_space_array() starts the version count here; every other
   *  version is stored over it. */
  static constexpr unsigned int base_addrspace = 1;
  void tie_base_addrspace(unsigned int idx, const expr2tc &val, bool lazily);
  /** A range tie_base_addrspace() holds back until a model is found or a
   *  context is pushed: asserted at once, they slow Z3 down (#13449). */
  struct lazy_tiet
  {
    expr2tc tie;
    unsigned int level;
    std::optional<unsigned int> asserted_at;
  };
  std::vector<lazy_tiet> lazy_ties;
  /** @return Whether any was still held back. */
  bool assert_lazy_ties();
  /** The context level of the first live read. It finds an object registered
   *  later only in the base version, which is therefore given that object's
   *  range. */
  std::optional<unsigned int> base_addrspace_read_at;
  /** Gives the base version INVALID's range, for a cast from an integer to
   *  name it; done at the context level invalid_tied_at. */
  void tie_base_addrspace_to_invalid();
  std::optional<unsigned int> invalid_tied_at;
  /** The object of a pointer convert_typecast_to_ptr() made, the context
   *  level it was made at, and the one close_int_to_ptr_objects() closed it
   *  at. */
  struct int_to_ptr_objectt
  {
    smt_astt object;
    unsigned int level;
    std::optional<unsigned int> closed_at;
  };
  std::vector<int_to_ptr_objectt> int_to_ptr_objects;
  void close_int_to_ptr_objects();

  /** A heap object symex allocated: the guard of the step that marks it valid
   *  in `__ESBMC_alloc`, the condition under which that step allocates it, and
   *  whether a free precedes it. In program order. On a path that does not
   *  allocate it, the object can still overlap a live one. */
  struct heap_allocationt
  {
    unsigned int obj;
    smt_astt guard;
    expr2tc allocates;
    bool may_reuse;
    unsigned int level;
  };
  std::vector<heap_allocationt> heap_allocations;
  /** The context level of the first free; empty before it. */
  std::optional<unsigned int> heap_freed_at;
  /** The number of the object @p address is the address of; none when it is not
   *  the address of a known object, or realloc renumbered that object. */
  std::optional<unsigned int> registered_object(const expr2tc &address);
  void note_heap_validity(const expr2tc &lhs, const expr2tc &rhs);
  /** Given which registered objects' ranges hold an integer, whether an object
   *  allocated after each of them holds it too, having taken its address once
   *  it was freed; null where none can. The integer names the newest one:
   *  naming each would rule the execution out (#13403). */
  std::vector<smt_astt>
  held_by_newer_object(const std::vector<smt_astt> &is_in_range);

  /** A pointer (in)equality convert_ptr_eq() made, whose address clause
   *  close_ptr_eq_sites() defines once every int-to-pointer object is known. */
  struct ptr_eq_sitet
  {
    smt_astt by_address;
    expr2tc side1;
    expr2tc side2;
    /** Whether each side may be offset from a pointer made from an integer. */
    bool offset1;
    bool offset2;
    unsigned int level;
    std::optional<unsigned int> closed_at;
  };
  std::vector<ptr_eq_sitet> ptr_eq_sites;
  void close_ptr_eq_sites();

  /** Where a pointer may come from: an integer or another object's bytes
   *  (base), or pointer arithmetic over such a pointer (offset). Only an
   *  offset one can reach a real object's address while its object is
   *  INVALID, so only it compares by address (#10905, #11477). */
  enum class int_provenancet
  {
    none,
    base,
    offset
  };
  /** The provenance of the SSA symbols assigned so far, once the formula's
   *  builder reports its assignments; until then any pointer may be offset. */
  std::optional<std::unordered_map<irep_idt, int_provenancet, irep_id_hash>>
    symbol_provenance;
  int_provenancet int_provenance(const expr2tc &e) const;
  bool may_be_int_offset(const expr2tc &e) const;

  /** The right-hand side of each SSA symbol whose provenance is not none, or
   *  nil when it has more than one, from which close_ptr_eq_sites() decides
   *  path by path whether a side is offset (#11477). */
  std::unordered_map<irep_idt, expr2tc, irep_id_hash> provenance_definitions;
  /** Whether a value is made from an integer (base) and whether it is offset
   *  from such a pointer, as formulas over the paths that build it, kept per
   *  struct member. */
  struct provenance_tagt
  {
    smt_astt base;
    smt_astt offset;
    /** Empty when base and offset describe every member. */
    std::vector<provenance_tagt> members;
  };
  struct provenance_memot;
  provenance_tagt provenance_tag(const expr2tc &e, provenance_memot &memo);
  provenance_tagt
  symbol_provenance_tag(const irep_idt &name, provenance_memot &memo);
  std::optional<provenance_tagt>
  struct_provenance_tag(const expr2tc &x, provenance_memot &memo);
  void track_pointer_provenance();
  /** The symbols symbol_provenance holds, in the order recorded, each with the
   *  context level it was recorded at. Another interleaving may define the
   *  same name differently, so a pop forgets them. */
  std::vector<std::pair<irep_idt, unsigned int>> provenance_levels;
  void pop_pointer_provenance();
  void note_pointer_provenance(const expr2tc &lhs, const expr2tc &rhs);

  struct operand_pair_hash
  {
    size_t operator()(const std::pair<expr2tc, expr2tc> &p) const
    {
      size_t seed = p.first.crc();
      esbmct::hash_combine(seed, p.second.crc());
      return seed;
    }
  };
  /** Operand pairs of every division seen by note_division_operands. Hashed:
   *  ordering them by expr2t::lt walked each operand tree per comparison. */
  std::unordered_set<std::pair<expr2tc, expr2tc>, operand_pair_hash>
    divided_operand_pairs;
  /** Assert that object @p obj_num overlaps none of the lower-numbered
   *  objects. A freeable one among @p registered is kept apart only while
   *  @p valid_objects, the `__ESBMC_alloc` version @p obj_num was registered
   *  under, holds it alive. */
  void finalize_pointer_chain(
    unsigned int obj_num,
    const expr2tc &valid_objects,
    const std::unordered_set<unsigned int> &registered,
    const std::unordered_set<unsigned int> &lazy);

  /** A registered object, the `__ESBMC_alloc` version it was registered
   *  under, the context level it was registered at, the one its layout was
   *  asserted at, if it has been, and an address below which it and every
   *  object registered before it fit side by side. */
  struct object_layoutt
  {
    unsigned int obj;
    expr2tc valid_objects;
    unsigned int level;
    std::optional<unsigned int> laid_out_at;
    BigInt extent;
    bool lazy;
  };
  /** Only a cast between a pointer and an integer reads an address, so the
   *  quadratic non-overlap constraints wait for the first one (#9221), unless
   *  the objects may not fit in the lower half of the address space without
   *  them: there the constraints decide which paths are feasible. */
  std::vector<object_layoutt> object_layouts;
  /** The context level the layout was first needed at. */
  std::optional<unsigned int> layout_needed_at;
  /** Record object @p obj_num, which reserves at most @p reserved addresses,
   *  and lay it out if the layout is needed. */
  void register_layout(unsigned int obj_num, const BigInt &reserved);
  void lay_out_objects();
  /** A non-overlap constraint between two objects, one of them registered
   *  lazily, asserted only once a model overlaps them. */
  struct lazy_layoutt
  {
    unsigned int obj1;
    unsigned int obj2;
    expr2tc no_overlap;
    unsigned int level;
    std::optional<unsigned int> asserted_at;
  };
  std::vector<lazy_layoutt> lazy_layouts;
  /** Whether the solver can be asked again after a model, and no formula is
   *  dumped that would lack the constraints held back. */
  bool may_assert_lazily() const;
  bool registering_lazily = false;

  /** Typecast data to bools */
  smt_astt convert_typecast_to_bool(const typecast2t &cast);
  /** Typecast to a fixedbv in bitvector mode */
  smt_astt convert_typecast_to_fixedbv_nonint(const expr2tc &cast);
  smt_astt convert_typecast_to_fixedbv_nonint_from_bv(const expr2tc &cast);
  smt_astt convert_typecast_to_fixedbv_nonint_from_bool(const expr2tc &cast);
  smt_astt convert_typecast_to_fixedbv_nonint_from_fixedbv(const expr2tc &cast);
  /** Typecast anything to an integer (but not pointers) */
  smt_astt convert_typecast_to_ints(const typecast2t &cast);
  smt_astt convert_typecast_to_ints_intmode(const typecast2t &cast);
  smt_astt convert_typecast_to_ints_from_fbv_sint(const typecast2t &cast);
  smt_astt convert_typecast_to_ints_from_unsigned(const typecast2t &cast);
  smt_astt convert_typecast_to_ints_from_bool(const typecast2t &cast);
  /** Typecast something (i.e. an integer) to a pointer */
  smt_astt convert_typecast_to_ptr(const typecast2t &cast);
  smt_astt name_object_by_value(
    const expr2tc &ptr,
    const expr2tc &target,
    smt_astt not_matched,
    smt_astt reused,
    bool from_byte_update);
  smt_astt address_holds(
    const expr2tc &ptr,
    unsigned int addrspace,
    const expr2tc &target,
    bool in_range);
  /** Typecast a pointer to an integer */
  smt_astt convert_typecast_from_ptr(const typecast2t &cast);
  expr2tc static_address_of(const expr2tc &ptr);
  /** Typecast structs to other structs */
  smt_astt convert_typecast_to_struct(const typecast2t &cast);
  /** Despatch a typecast expression to a more specific typecast method */
  smt_astt convert_typecast(const expr2tc &expr);
  /** Typecast to a floatbv*/
  smt_astt convert_typecast_to_fpbv(const typecast2t &cast);
  /** Typecast from a floatbv */
  smt_astt convert_typecast_from_fpbv(const typecast2t &cast);
  /** Round a real to an integer; not straightforward at all. */
  smt_astt round_real_to_int(smt_astt a);
  /** Round a fixedbv to an integer. */
  smt_astt
  round_fixedbv_to_int(smt_astt a, unsigned int width, unsigned int towidth);
  /** Whether `rounding_mode`, constant or symbolic, is `m`; false if nil. */
  smt_astt
  rounding_mode_is(const expr2tc &rounding_mode, ieee_floatt::rounding_modet m);

  /** Round an SMT integer from a \p source_width-bit type to \p fbv_type
   *  under \p rounding_mode, overflowing to the infinity sentinel. Used for
   *  int->fp casts under --ir-ieee. */
  smt_astt round_int_to_fp(
    smt_astt int_val,
    const floatbv_type2t &fbv_type,
    unsigned int source_width,
    const expr2tc &rounding_mode);

  /** Prep call for creating a tuple array */
  smt_astt tuple_array_create_despatch(const expr2tc &expr, smt_sortt domain);

  /** Convert a boolean to a bitvector with one bit. */
  smt_astt make_bool_bit(smt_astt a);
  /** Convert a bitvector with one bit to a boolean. */
  smt_astt make_bit_bool(smt_astt a);

  /** Given an array index, extract the lower n bits of it, where n is the
   *  bitwidth of the array domain. */
  expr2tc fix_array_idx(const expr2tc &idx, const type2tc &array_type);
  /** For a multi-dimensional array, convert the type into a single dimension
   *  array. This works by concatenating the domain widths together into one
   *  large domain. */
  type2tc flatten_array_type(const type2tc &type);
  /** Get the base subtype of an array, delving through any intermediate
   *  multidimensional arrays. */
  type2tc get_flattened_array_subtype(const type2tc &type);
  /** Fetch the number of elements in an array (the domain). */
  expr2tc array_domain_to_width(const type2tc &type);

  /** For the given type, replace all instances of a pointer type with the
   *  struct representation of it. */
  void rewrite_ptrs_to_structs(type2tc &type);

  /** When dealing with multi-dimensional arrays, and selecting one element
   *  out of several dimensions, reduce it to an expression on a single
   *  dimensional array, by concatenating the indexes. Works in conjunction
   *  with flatten_array_type. */
  expr2tc decompose_select_chain(const expr2tc &expr, expr2tc &base);
  /** Like decompose_select_chain, but for multidimensional stores. */
  expr2tc decompose_store_chain(const expr2tc &expr, expr2tc &base);

  /** One element update an array `with` denotes, as an index into the array's
   *  flattened form and the value stored there. */
  struct flat_storet
  {
    expr2tc index;
    expr2tc value;
  };

  /** Name every element of a row being written whole as a store of the
   *  corresponding read out of it, at @p offset in the flattened array.
   *  Requires the row's stride to be a compile-time constant, which both
   *  call sites establish. */
  void expand_row_stores(
    const expr2tc &row,
    const expr2tc &offset,
    std::vector<flat_storet> &stores);

  /** Decompose an array `with` into the flat element updates it denotes,
   *  oldest first, giving back the array the chain is rooted at. Unlike
   *  decompose_store_chain(), keeps every store a row carries. */
  bool decompose_stores(
    const expr2tc &expr,
    const expr2tc &offset,
    std::vector<flat_storet> &stores,
    expr2tc &base);

  /** Prepare an array_of expression by flattening its dimensions, if it
   *  has more than one. */
  smt_astt convert_array_of_prep(const expr2tc &expr);
  /** Create an array of pointers; expects the init_val to be null, because
   *  there's no other way to initialize a pointer array in C, AFAIK. */
  smt_astt pointer_array_of(const expr2tc &init_val, unsigned long array_width);

  typedef std::unordered_map<irep_idt, unsigned int, irep_id_hash>
    member_positionst;
  const member_positionst &positions_of_members(const type2tc &t) const;
  unsigned int
  get_member_name_field(const type2tc &t, const irep_idt &name) const;
  unsigned int
  get_member_name_field(const type2tc &t, const expr2tc &name) const;

  // Ours:
  /** Given an array expression, attempt to extract its valuation from the
   *  solver model, computing a constant_array2tc by calling get_array_elem. */
  expr2tc get_array(const type2tc &type, smt_astt array);
  expr2tc get_array(const expr2tc &expr);

  void delete_all_asts();

  /** @} */

  // Types

  // Type for (optional) AST cache

  struct smt_cache_entryt
  {
    const expr2tc val;
    smt_astt ast;
    unsigned int level;
  };

  typedef boost::multi_index_container<
    smt_cache_entryt,
    boost::multi_index::indexed_by<
      boost::multi_index::hashed_unique<
        BOOST_MULTI_INDEX_MEMBER(smt_cache_entryt, const expr2tc, val)>,
      boost::multi_index::ordered_non_unique<
        BOOST_MULTI_INDEX_MEMBER(smt_cache_entryt, unsigned int, level),
        std::greater<>>>>
    smt_cachet;

  typedef std::unordered_map<type2tc, smt_sortt, type2_hash> smt_sort_cachet;

  // Members
  /** Number of un-popped context pushes encountered so far. */
  unsigned int ctx_level;

  /** A cache mapping expressions to converted SMT ASTs. */
  smt_cachet smt_cache;
  /** A cache of converted type2tc's to smt sorts */
  smt_sort_cachet sort_cache;

  /** Position of each member name in a struct type. */
  mutable std::unordered_map<type2tc, member_positionst, type2_hash>
    member_positions;
  /** Equal struct types are often distinct nodes, and a hit in
   *  member_positions then compares every member. Each entry holds its node, so
   *  the address is not reused while the entry exists. */
  mutable std::
    unordered_map<const type2t *, std::pair<type2tc, const member_positionst *>>
      member_positions_by_node;

  /** Model-value cache for l_get(). Holds the current model's boolean
   *  assignments; cleared on every model-changing transition (pre_solve,
   *  push_ctx, pop_ctx) so a hit always reflects the latest solve. Keyed
   *  by the boolean smt_ast pointer (solver ASTs are hash-consed, so
   *  identical pointer ⇒ identical term ⇒ identical model value). */
  std::unordered_map<smt_astt, tvt> l_get_cache;
  /** Model-value cache for get_by_ast(), on the same terms and with the same
   *  invalidation as l_get_cache. The pointer key is safe because pop_ctx
   *  clears this map before deleting any smt_ast, so an address cannot be
   *  reused while an entry for it survives. The stored type gates reuse
   *  rather than keying it: the same bit-vector reads differently as signed
   *  or unsigned. */
  std::unordered_map<smt_astt, std::pair<type2tc, expr2tc>> get_ast_cache;
  /** The expression get() and friends are reading from the model, nil
   *  otherwise. An assertion meanwhile discards that model (#8097). */
  expr2tc reading_model;
  /** Pointer_logict object, which contains some code for formatting how
   *  pointers are displayed in counter-examples. This is a list so that we
   *  can push and pop data when context push/pop operations occur. */
  std::list<pointer_logict> pointer_logic;
  /** Constant struct representing the implementation of the pointer type --
   *  i.e., the struct type that pointers get translated to. */
  type2tc pointer_struct;
  /** The type of the machine integer that can store a pointer. */
  type2tc machine_ptr;
  /** Sort for booleans. For fast access. */
  smt_sortt boolean_sort;
  /** Whether we are encoding expressions in integer mode or not. */
  bool int_encoding;
  /** Whether --ir-ieee mode is active (integer encoding with IEEE float
   * semantics). */
  bool ir_ieee;
  /** A namespace containing all the types in the program. Used to resolve the
   *  rare case where we're doing some pointer arithmetic and need to have the
   *  concrete type of a pointer. */
  const namespacet &ns;
  /* Options contain all the parameters set by the user to run ESBMC */
  const optionst &options;

  bool ptr_foo_inited;

  smt_astt null_ptr_ast;
  smt_astt invalid_ptr_ast;

  /** Counter for generating unique bound-variable names in quantifiers. */
  size_t quantifier_counter = 0;

  /** An array lambda array_convt encodes as an unbounded array. It only
   *  constrains the elements at the indices it has recorded, so a quantified
   *  definition would constrain none of them (#13478). */
  struct flattened_lambda
  {
    expr2tc lambda;
    smt_astt array;
    unsigned int level;
    /** The indices defined so far, and the context level of each. */
    std::unordered_map<expr2tc, unsigned int, irep2_hash> defined;
  };
  std::vector<flattened_lambda> flattened_lambdas;
  /** Define every flattened lambda at the indices its array has recorded. */
  void define_flattened_lambdas();
  void define_flattened_lambdas_from(size_t first);
  smt_astt convert_array_lambda(const expr2tc &expr);
  /** @p lambda as the backend's own lambda, or nullptr. */
  smt_astt convert_native_lambda(
    const array_lambda2t &lambda,
    const expr2tc &array,
    smt_sortt sort);
  void define_flattened_lambda_at(size_t lambda, const expr2tc &idx);

  /** One recorded uninterpreted-function application in the Ackermannisation
   *  fallback: the argument asts, the fresh result ast, and the context level
   *  at which it was created (so it can be pruned on the matching pop, since
   *  pop_ctx deletes the asts made since the push). */
  struct uf_ackermann_entry
  {
    std::vector<smt_astt> args;
    smt_astt result;
    unsigned int level;
  };
  /** Per-name history of uninterpreted-function applications, used only by the
   *  Ackermannisation fallback in the base mk_smt_uninterpreted_function (for
   *  backends without native UF support). A later application of the same name
   *  is tied to each earlier one by an (args equal => results equal)
   *  assumption. */
  std::unordered_map<std::string, std::vector<uf_ackermann_entry>>
    uf_ackermann_history;
  /** Counter for the fresh result symbols minted by the Ackermann fallback. */
  size_t uf_ackermann_counter = 0;

  /** One pointer flattened to its machine representation by a bitcast. See
   *  convert_bitcast()'s helpers in smt_bitcast.cpp. */
  struct ptr_flatten_entry
  {
    smt_astt address;
    smt_astt pointer;
    /** The flattening step's guard: an unexecuted step can flatten any
     *  pointer. */
    smt_astt guard;
    /** points_into_heap() of the pointer. */
    smt_astt in_heap;
    unsigned int level;
    size_t id;
  };
  /** Every flattened pointer in this context. Pruned on pop_ctx like
   *  uf_ackermann_history, whose asts have the same lifetime. */
  std::vector<ptr_flatten_entry> ptr_flatten_history;
  /** The bit-vector each float built by a bits-to-float bitcast was made
   *  from, with the context level it was made at. Reading the float's bits
   *  back returns that bit-vector: SMT-LIB leaves the bits of a NaN
   *  unspecified, so a native round trip need not be the identity (#10887).
   *  Pruned on pop_ctx like ptr_flatten_history. */
  std::unordered_map<smt_astt, std::pair<smt_astt, unsigned int>> fp_bits;
  /** fp_bits for a float stored into an array symbol: the bits behind
   *  `symbol[index]` once `symbol` is assigned `with(..., index, float)`.
   *  The read is a select, not the float itself, so fp_bits misses it.
   *  The first entry is kept, as in ptr_flow. */
  std::unordered_map<expr2tc, std::pair<smt_astt, unsigned int>, irep2_hash>
    stored_fp_bits;
  /** fp_bits under --ir, keyed by the float's real and its width: a widening
   *  cast keeps the real, but not the bits. Pruned on pop_ctx like fp_bits. */
  std::map<std::pair<smt_astt, unsigned int>, std::pair<smt_astt, unsigned int>>
    int_mode_fp_bits_of;
  /** Each finite float constant converted under --ir-ieee: its real, its
   *  bits, its width and the context level it was made at. Bits equal to a
   *  constant's are that constant, see int_mode_fp_from_bits. Pruned on
   *  pop_ctx. */
  struct int_mode_fp_constant
  {
    smt_astt value;
    smt_astt bits;
    unsigned int width;
    unsigned int level;
  };
  std::vector<int_mode_fp_constant> int_mode_fp_constants;
  /** The most flattens one rebuilt pointer is defined over; see
   *  decode_pointer_repr(). */
  static constexpr size_t max_rebuild_sources = 32;
  /** Each flattening bitcast converted so far, for steps that hit it in the
   *  conversion cache. */
  std::unordered_map<expr2tc, ptr_flatten_entry, irep2_hash> flattened;
  /** The context level and id of each flatten of a pointer, by its value: a
   *  flatten inside an aggregate converted in an earlier step is a cache hit
   *  too, and the step names only the pointer (#9937). */
  std::unordered_map<
    expr2tc,
    std::vector<std::pair<unsigned int, size_t>>,
    irep2_hash>
    flattened_values;
  /** Record a flattened pointer under the current step's guard, tied to every
   *  earlier one, and return its id. */
  size_t record_flattened_pointer(
    smt_astt address,
    smt_astt pointer,
    smt_astt in_heap);
  /** Whether @p ptr names a heap object and its address lies in that object's
   *  range, one past the end included. */
  smt_astt points_into_heap(const expr2tc &ptr);
  /** Whether a step converted so far may free a heap object, and whether a
   *  heap object was registered after one. Never reset: a stale value only
   *  weakens the address tie. */
  bool heap_freed = false;
  bool address_reusable = false;

  /** The SSA step being converted: its guard, the flattens its operands may
   *  hold (all a rebuild in it reads), those it makes, and the symbol it
   *  assigns. Null and empty outside a step. */
  smt_astt step_guard = nullptr;
  std::set<size_t> step_sources;
  std::set<size_t> step_flattens;
  std::string step_assigned;
  expr2tc step_overwritten;
  /** The pointer byte update the step stores, and where. */
  expr2tc step_stored;
  expr2tc step_stored_at;
  /** The bits each pointer byte update stored, by where it stored them, and
   *  the context level it was converted at. */
  std::unordered_map<expr2tc, std::pair<smt_astt, unsigned int>, irep2_hash>
    stored_pointer_bits;
  /** The bytes of an Int-mode pointer address, as fresh variables tied to it
   *  by one linear equation, and the context level they were made at. */
  std::unordered_map<smt_astt, pointer_address_bytest> pointer_address_bytes;
  size_t flatten_count = 0;
  /** The flattens each SSA symbol's value may hold, and the context level it
   *  was recorded at. The first entry is kept: with --smt-during-symex,
   *  --multi-property encodes a step again in a context it then pops, while
   *  the first encoding stays asserted (#13327). */
  std::unordered_map<std::string, std::pair<unsigned int, std::set<size_t>>>
    ptr_flow;
  void begin_step(const expr2tc &guard, const expr2tc &cond);
  void note_assignment(const expr2tc &lhs, const expr2tc &rhs);
  void end_step();

  /** Map from SSA symbol name to its forall/exists irep2 expression.
   *  Populated in convert_assign when a symbol is assigned a quantifier
   *  expression; used in convert_ast to inline nested quantifier bodies
   *  before substituting the outer bound variable. */
  std::unordered_map<irep_idt, expr2tc, irep_id_hash> forall_defs_;

  /** Mapping of name prefixes to use counts: when we want a fresh new name
   *  with a particular prefix, this map stores how many times that prefix has
   *  been used, and thus what number should be appended to make the name
   *  unique. */
  std::map<std::string, unsigned int> fresh_map;

  /** Integer recording how many times the address space allocation record
   *  array has been modified. Essentially, this is like the SSA variable
   *  number, for an array we build / modify at conversion time. In a list so
   *  that we can support push/pop operations. */
  std::list<unsigned int> addr_space_sym_num;
  /** Type of the address space allocation records. Currently a start address
   *  integer and an end address integer. */
  type2tc addr_space_type;
  /** Type of the array of address space allocation records, used where the
   *  solver has no native arrays, or the formula registers many objects; see
   *  assert_addrspace_stores(). */
  type2tc addr_space_arr_type;
  /** The objects given an address so far, each mapped to whether it is a heap
   *  object that may be freed. In a list to support pushing and popping. */
  std::list<std::map<unsigned, bool>> addr_space_data;

  /** Holds the `__ESBMC_alloc` symbol convert_terminal() was last invoked with.
   */
  expr2tc current_valid_objects_sym;
  /** Its value at each open push_ctx(), restored by pop_ctx(): a version from
   *  the popped context has lost its definition. */
  std::vector<expr2tc> valid_objects_sym_stack;

  // XXX - push-pop will break here.
  typedef std::map<std::string, smt_astt> renumber_mapt;
  std::vector<renumber_mapt> renumber_map;

  /** Lifetime tracking of smt ast's. When a context is pop'd, all the ASTs
   *  created in that context are freed. */
  std::vector<smt_astt> live_asts;
  /** Accounting of live_asts for push/pop. Records the number of pointers
   *  contained when a push occurred. On pop, the live_asts vector is reset
   *  back to that point. */
  std::vector<unsigned int> live_asts_sizes;

  tuple_iface *tuple_api;
  array_iface *array_api;
  fp_convt *fp_api;
  ra_apit *ra_api;
  std::unique_ptr<ir_ieee_convt> ir_ieee_api;

  // Workaround for integer shifts. This is an array of the powers of two,
  // up to 2^64.
  smt_astt int_shift_op_array;
  /** 2^count under integer encoding, for the shift operators. */
  smt_astt int_shift_power(const expr2tc &count);

  /** a & mask in two's complement over unbounded integers, or nullptr when the
   *  mask has too many runs of ones for a sum of remainders to pay off. */
  smt_astt int_and_constant(smt_astt a, const BigInt &mask);
  /** The bitand, bitor or bitxor `expr` under integer encoding if an operand is
   *  a constant int_and_constant() takes, else nullptr. */
  smt_astt
  int_constant_bitop(const expr2tc &expr, const std::vector<smt_astt> &args);
  smt_astt
  convert_bitop(const expr2tc &expr, const std::vector<smt_astt> &args);

private:
  // A solver's native interface is the solver itself, so only these are freed.
  std::unique_ptr<tuple_iface> owned_tuple_api;
  std::unique_ptr<array_convt> owned_array_api;
  std::unique_ptr<fp_convt> owned_fp_api;

  expr2tc get_by_ast_uncached(const type2tc &type, smt_astt a);

  double convert_rational_to_double(
    const BigInt &numerator,
    const BigInt &denominator);
};

/** Given an array type, create a type2tc representing its domain. */
type2tc make_array_domain_type(const array_type2t &arr);

/** Return the SMT domain bit-width for an array type.
 *  For constant-size arrays this is the minimum bit-width needed to represent
 *  every valid index.  For VLA, dynamic, or infinite arrays the size is not
 *  statically known, so the machine word size is returned as a safe default. */
unsigned long array_domain_width_or_word_size(const array_type2t &arr);

// Define here to enable inlining
inline smt_ast::smt_ast(smt_solver_baset *ctx, smt_sortt s)
  : sort(s), context(ctx)
{
  assert(sort != nullptr);
  ctx->live_asts.push_back(this);
}

/* Type for push/pop-aware symbol table cache, required by some solvers */

struct symtab_entryt
{
  std::string val;
  smt_astt ast;
  unsigned int level;

  symtab_entryt(std::string val, smt_astt ast, unsigned int level)
    : val(std::move(val)), ast(ast), level(level)
  {
  }
};

typedef boost::multi_index_container<
  symtab_entryt,
  boost::multi_index::indexed_by<
    boost::multi_index::hashed_unique<
      BOOST_MULTI_INDEX_MEMBER(symtab_entryt, std::string, val)>,
    boost::multi_index::ordered_non_unique<
      BOOST_MULTI_INDEX_MEMBER(symtab_entryt, unsigned int, level),
      std::greater<>>>>
  symtabt;

#endif /* _ESBMC_PROP_SMT_SMT_SOLVER_H_ */
