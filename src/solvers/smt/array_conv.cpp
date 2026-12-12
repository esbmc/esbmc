#include <algorithm>
#include <set>
#include <solvers/smt/array_conv.h>
#include <util/lang/c_types.h>
#include <utility>

// Under --ir an index is an Int, so an index literal must be one too.
static smt_astt
index_literal(smt_solver_baset *ctx, unsigned long i, std::size_t width)
{
  return ctx->int_encoding ? ctx->mk_smt_int(BigInt(i))
                           : ctx->mk_smt_bv(BigInt(i), width);
}

static inline bool array_indexes_are_same(
  const array_convt::idx_record_containert &a,
  const array_convt::idx_record_containert &b)
{
  if (a.size() != b.size())
    return false;

  for (auto const &e : a)
  {
    if (b.find(e.idx) == b.end())
      return false;
  }

  return true;
}

array_convt::array_convt(smt_solver_baset *_ctx)
  : array_iface(true, true), ctx(_ctx)
{
}

void array_convt::convert_array_assign(const array_ast *src, smt_astt sym)
{
  // Implement array assignments by simply making the destination AST track the
  // same array. No new variables need to be introduced, saving lots of
  // searching hopefully. This works because we're working with an SSA program
  // where the source array will never be modified.

  // Get a mutable reference to the destination
  array_ast *destination = const_cast<array_ast *>(array_downcast(sym));
  const array_ast *source = src;

  // Copying would leave the elements already read from the destination
  // unconstrained. An unbounded array's equality is encoded only once its
  // indexes are known, so it keeps the copy.
  if (destination->read && !is_unbounded_array(destination->sort))
  {
    ctx->assert_ast(mk_bounded_array_equality(source, destination));
    return;
  }

  // Copying into a pre-existing destination is only safe while the destination
  // is current-level: array_fields would otherwise outlive the ASTs it names
  // once pop_ctx runs, and base_array_id would index the containers
  // pop_array_ctx resizes. That invariant is the one tuple assign relies on too
  // (smt_tuple_node_ast.cpp), and it held across 2133 CORE push/pop tests.

  // And copy across it's valuation
  destination->array_fields = source->array_fields;
  destination->base_array_id = source->base_array_id;
  destination->array_update_num = source->array_update_num;
}

void array_convt::set_initial_reader(smt_astt array, initial_readert reader)
{
  initial_readers[array_downcast(array)->base_array_id] = std::move(reader);
}

unsigned int array_convt::new_array_id()
{
  unsigned int new_base_array_id = array_indexes.size();

  // Pouplate tracking data with empty containers
  idx_record_containert tmp_set;
  array_indexes.push_back(tmp_set);

  array_select_containert tmp2;
  array_selects.push_back(tmp2);

  array_update_containert tmp3;
  array_updates.push_back(tmp3);

  index_map_containert tmp4;
  expr_index_map.push_back(tmp4);

  // Aimless piece of data, just to keep indexes in iarray_updates and
  // array_selects in sync.
  struct array_with w;
  w.converted = false;
  w.is_ite = false;
  w.idx = expr2tc();
  w.ctx_level = UINT_MAX; // ahem
  w.update_level = 0;
  array_updates[new_base_array_id].insert(w);

  touched_array_sett touched;

  // Insert self into 'touched' arrays
  touched_arrayt t;
  t.array_id = new_base_array_id;
  t.ctx_level = ctx->ctx_level;
  touched.insert(t);

  array_relations.push_back(touched);

  array_valuation.emplace_back();
  array_valuation.back().emplace_back();

  return new_base_array_id;
}

smt_astt array_convt::mk_array_symbol(
  const std::string &name,
  smt_sortt ms,
  smt_sortt subtype)
{
  if (subtype->id == SMT_SORT_ARRAY)
  {
    log_error("--array-flattener does not support arrays of vectors");
    abort();
  }

  // Create new AST storage
  array_ast *mast = new_ast(ms);
  mast->symname = name;

  if (is_unbounded_array(mast->sort))
  {
    // Don't attempt to initialize: this array is of unbounded size. Instead,
    // record a fresh new array.

    // Array ID: identifies an array at a level that corresponds to 'level1'
    // renaming, or having storage in C. Accumulates a history of selects and
    // updates.
    mast->base_array_id = new_array_id();
    mast->array_update_num = 0;

    array_subtypes.push_back(subtype);

    return mast;
  }

  // For bounded arrays, populate it's storage vector with a bunch of fresh bvs
  // of the correct sort. is_unbounded_array() above guarantees a domain width
  // <= 10 here, so 1UL << domain_width stays well within range (computing it
  // before the unbounded check would shift by up to the full index width and
  // is undefined behaviour once that reaches 64).
  size_t array_size = 1UL << ms->get_domain_width();
  mast->array_fields.reserve(array_size);

  unsigned long i;
  for (i = 0; i < array_size; i++)
  {
    smt_astt a = ctx->mk_fresh(subtype, "array_fresh_array::");
    mast->array_fields.push_back(a);
  }

  return mast;
}

smt_astt array_convt::mk_select(
  const array_ast *ma,
  const expr2tc &idx,
  smt_sortt ressort)
{
  // Create a select: either hand off to the unbounded implementation, or
  // continue for bounded-size arrays
  if (is_unbounded_array(ma->sort))
    return mk_unbounded_select(ma, idx, ressort);

  assert(ma->array_fields.size() != 0);

  // If this is a constant index, then simply access the designated element.
  if (is_constant_int2t(idx))
  {
    const constant_int2t &intref = to_constant_int2t(idx);
    unsigned int intval = intref.value.to_uint64();
    /* array_fields is indexed 0..size()-1, so an index equal to size() is
     * already out of range; `>` let it through to an out-of-bounds read. */
    if (intval >= ma->array_fields.size())
      // Return a fresh value.
      return ctx->mk_fresh(ressort, "array_mk_select_badidx::");

    // Otherwise,
    return ma->array_fields[intval];
  }

  // For undetermined indexes, create a large case switch across all values.
  smt_astt fresh = ctx->mk_fresh(ressort, "array_mk_select::");
  smt_astt real_idx = ctx->convert_ast(idx);
  size_t dom_width = ma->sort->get_domain_width();

  assert(ma->array_fields.size() >= 1);
  smt_astt theval = fresh; // Failed-to-look-up value
  for (unsigned long i = 0; i < ma->array_fields.size(); i++)
  {
    smt_astt tmp_idx = index_literal(ctx, i, dom_width);
    smt_astt idx_eq = real_idx->eq(ctx, tmp_idx);
    theval = ma->array_fields[i]->ite(ctx, idx_eq, theval);
  }

  return theval;
}

smt_astt array_convt::mk_store(
  const array_ast *ma,
  const expr2tc &idx,
  smt_astt value,
  smt_sortt ressort)
{
  // Create a store: initially, consider whether to hand off to the unbounded
  // implementation.
  if (is_unbounded_array(ma->sort))
    return mk_unbounded_store(ma, idx, value, ressort);

  assert(ma->array_fields.size() != 0);

  array_ast *mast = new_ast(ressort, ma->array_fields);

  // If this is a constant index, simply update that particular field.
  if (is_constant_int2t(idx))
  {
    const constant_int2t &intref = to_constant_int2t(idx);
    unsigned int intval = intref.value.to_uint64();
    // Same off-by-one as mk_select, except the access below is a write.
    if (intval >= ma->array_fields.size())
      return ma;

    // Otherwise,
    mast->array_fields[intval] = value;
    return mast;
  }

  // For undetermined indexes, conditionally update each element of the bounded
  // array.
  smt_astt real_idx = ctx->convert_ast(idx);
  smt_astt real_value = value;
  size_t dom_width = mast->sort->get_domain_width();

  for (unsigned long i = 0; i < mast->array_fields.size(); i++)
  {
    smt_astt this_idx = index_literal(ctx, i, dom_width);
    smt_astt idx_eq = real_idx->eq(ctx, this_idx);

    smt_astt new_val = real_value->ite(ctx, idx_eq, mast->array_fields[i]);
    mast->array_fields[i] = new_val;
  }

  return mast;
}

void array_convt::record_index(unsigned int arrid, const expr2tc &idx)
{
  // A cross-id ITE or equality needs its arrays to share one index set, and
  // join_array_indexes only runs at an ITE or before solving. Hand the index
  // to every array already joined to this one, so that add_new_indexes never
  // re-executes a joining ITE against a remote array lacking it.
  idx_record r = {idx, ctx->ctx_level};
  array_indexes[arrid].insert(r);
  if (arrid < array_relations.size())
    for (auto const &joined : array_relations[arrid])
      array_indexes[joined.array_id].insert(r);
}

smt_astt array_convt::mk_unbounded_select(
  const array_ast *ma,
  const expr2tc &real_idx,
  smt_sortt ressort [[maybe_unused]])
{
  // Store everything about this select, and return a free variable, that then
  // gets constrained at the end of conversion to tie up with the correct
  // value.

  record_index(ma->base_array_id, real_idx);

  // Corner case: if the idx we're selecting is the last one updated, just
  // use that piece of AST. This simplifies things later.
  const array_with &w =
    get_array_update(ma->base_array_id, ma->array_update_num);
  if (ma->array_update_num != 0 && !w.is_ite)
  {
    if (real_idx == w.idx)
      return w.u.w.val;
  }

  // If the index has /already/ been selected for this particular array ast,
  // then we should return the fresh variable representing that select,
  // rather than adding another one.
  // XXX: this is a list/vec. Bad.
  array_select_containert::nth_index<0>::type &array_num_idx =
    array_selects[ma->base_array_id].get<0>();
  auto pair = array_num_idx.equal_range(ma->array_update_num);

  for (auto &it = pair.first; it != pair.second; it++)
  {
    if (it->idx == real_idx)
    {
      // Aha -- unless this is still the placeholder inserted below, meaning a
      // re-entrant select: convert_ast() on the index has led back here before
      // apply_new_selects() could fill the value in. That entry is what breaks
      // the cycle, so we must not recurse to compute it. Hand out a free value
      // and let apply_new_selects() bind it by equality, which it already does
      // for an entry that arrives pre-filled. Returning the placeholder as-is
      // handed NULL to callers that use the result immediately, such as
      // finalize_pointer_chain() (esbmc/esbmc#595).
      if (it->val == nullptr)
        it->val = ctx->mk_fresh(ressort, "array_deferred_select::");
      return it->val;
    }
  }

  struct array_select sel;
  sel.converted = false;
  sel.src_array_update_num = ma->array_update_num;
  sel.idx = real_idx;
  sel.val = NULL;
  sel.ctx_level = ctx->ctx_level;

  // Record this index
  auto it = array_selects[ma->base_array_id].insert(sel);

  // Convert index; it might trigger an array_of, or something else, which
  // fiddles with other arrays.
  ctx->convert_ast(real_idx);

  add_new_indexes();
  apply_new_selects();

  return it.first->val;
}

smt_astt array_convt::mk_unbounded_store(
  const array_ast *ma,
  const expr2tc &idx,
  smt_astt value,
  smt_sortt ressort)
{
  // Store everything about this store, and suitably adjust all fields in the
  // array at the end of conversion so that they're all consistent.

  record_index(ma->base_array_id, idx);

  // More nuanced: allocate a new array representation.
  array_ast *newarr = new_ast(ressort);
  newarr->base_array_id = ma->base_array_id;
  newarr->array_update_num = array_updates[ma->base_array_id].size();

  // Record update
  struct array_with w;
  w.converted = false;
  w.is_ite = false;
  w.idx = idx;
  w.u.w.src_array_update_num = ma->array_update_num;
  w.u.w.val = value;
  w.ctx_level = ctx->ctx_level;
  w.update_level = newarr->array_update_num;
  array_updates[ma->base_array_id].insert(w);

  // Add storage for the eventual collation of all these values
  array_valuation[ma->base_array_id].emplace_back();

  // Convert index; it might trigger an array_of, or something else, which
  // fiddles with other arrays.
  ctx->convert_ast(idx);

  add_new_indexes();
  execute_new_updates();

  // Result is the new array id goo.
  return newarr;
}

smt_astt array_convt::array_ite(
  smt_astt cond,
  const array_ast *true_arr,
  const array_ast *false_arr,
  smt_sortt thesort)
{
  // As ever, switch between ite's of unbounded arrays or bounded ones.
  if (is_unbounded_array(true_arr->sort))
    return unbounded_array_ite(cond, true_arr, false_arr, thesort);

  // For each element, make an ite.
  assert(
    true_arr->array_fields.size() != 0 &&
    true_arr->array_fields.size() == false_arr->array_fields.size());
  array_ast *mast = new_ast(thesort);
  unsigned long i;
  for (i = 0; i < true_arr->array_fields.size(); i++)
  {
    // One ite pls.
    smt_astt res =
      true_arr->array_fields[i]->ite(ctx, cond, false_arr->array_fields[i]);
    mast->array_fields.push_back(res);
  }

  return mast;
}

smt_astt array_convt::unbounded_array_ite(
  smt_astt cond,
  const array_ast *true_arr,
  const array_ast *false_arr,
  smt_sortt thesort)
{
  // We can perform ite's between distinct array id's, however the precondition
  // is that they must share the same set of array indexes, otherwise there's
  // the potential for data loss.

  unsigned int new_arr_id =
    std::min(true_arr->base_array_id, false_arr->base_array_id); // yolo

  array_ast *newarr = new_ast(thesort);
  newarr->base_array_id = new_arr_id;
  newarr->array_update_num = array_updates[true_arr->base_array_id].size();

  struct array_with w;
  w.converted = false;
  w.is_ite = true;
  w.idx = expr2tc();
  w.u.i.true_arr_ast = true_arr;
  w.u.i.false_arr_ast = false_arr;
  w.u.i.cond = cond;
  w.ctx_level = ctx->ctx_level;
  w.update_level = newarr->array_update_num;
  array_updates[new_arr_id].insert(w);

  // Add storage for the eventual collation of all these values
  array_valuation[new_arr_id].emplace_back();

  add_new_indexes();
  join_array_indexes();
  execute_new_updates();
  add_array_equalities();

  return newarr;
}

smt_astt
array_convt::convert_array_of(smt_astt init_val, unsigned long domain_width)
{
  // Create a new array, initialized with init_val
  smt_sortt dom_sort = ctx->mk_int_bv_sort(domain_width);
  smt_sortt idx_sort = init_val->sort;

  smt_sortt arr_sort = ctx->mk_array_sort(dom_sort, idx_sort);
  return convert_array_of_wsort(init_val, domain_width, arr_sort);
}

smt_astt array_convt::convert_array_of_wsort(
  smt_astt init_val,
  unsigned long domain_width,
  smt_sortt arr_sort)
{
  if (is_unbounded_array(arr_sort))
  {
    // If this is an unbounded array, simply store the value of the initializer
    // and constraint values at a later date. Heavy lifting is performed by
    // mk_array_symbol.
    std::string name = ctx->mk_fresh_name("array_of_unbounded::");
    smt_astt r = mk_array_symbol(name, arr_sort, init_val->sort);

    struct array_of_val_rec v;
    v.array_id = array_downcast(r)->base_array_id;
    v.value = init_val;
    v.ctx_level = ctx->ctx_level;
    array_of_vals.insert(v);

    return r;
  }

  // For bounded arrays, simply store the initializer in the explicit vector
  // of elements, x times.
  array_ast *mast = new_ast(arr_sort);
  unsigned long array_size = 1UL << domain_width;
  for (unsigned long i = 0; i < array_size; i++)
    mast->array_fields.push_back(init_val);

  return mast;
}

smt_astt
array_convt::encode_array_equality(const array_ast *a1, const array_ast *a2)
{
  // Record an equality between two arrays at this point in time. To be
  // implemented at constraint time.

  /* Both operands are resolved through array_valuation[id][update], so this
   * pair is the identity of an array state, and only an unbounded array
   * carries one -- a bounded one leaves both fields unset. */
  assert(is_unbounded_array(a1->sort) && is_unbounded_array(a2->sort));

  /* Same id and update level: the element-wise encoding would compare a
   * valuation vector with itself, and that vector is empty when the array was
   * never selected (#6794). */
  if (
    a1->base_array_id == a2->base_array_id &&
    a1->array_update_num == a2->array_update_num)
    return ctx->mk_smt_bool(true);

  struct array_equality e;
  e.arr1_id = a1->base_array_id;
  e.arr2_id = a2->base_array_id;
  e.arr1_update_num = a1->array_update_num;
  e.arr2_update_num = a2->array_update_num;

  e.result = NULL;

  auto it = array_equalities.insert(std::make_pair(ctx->ctx_level, e));

  add_new_indexes();
  add_array_equalities();

  return it->second.result;
}

smt_astt
array_convt::mk_bounded_array_equality(const array_ast *a1, const array_ast *a2)
{
  assert(a1->array_fields.size() == a2->array_fields.size());

  smt_solver_baset::ast_vec eqs;
  for (unsigned int i = 0; i < a1->array_fields.size(); i++)
  {
    eqs.push_back(a1->array_fields[i]->eq(ctx, a2->array_fields[i]));
  }

  return ctx->make_n_ary_and(eqs);
}

expr2tc
array_convt::get_array_elem(smt_astt a, uint64_t index, const type2tc &subtype)
{
  // During model building: get the value of an array at a particular, explicit,
  // index.
  const array_ast *mast = array_downcast(a);

  if (!is_unbounded_array(a->sort) && (index < mast->array_fields.size()))
    return ctx->get_by_ast(subtype, mast->array_fields[index]);

  if (mast->base_array_id >= array_valuation.size())
  {
    // This is an array that was not previously converted, therefore doesn't
    // appear in the valuation table. Therefore, all its values are free.
    return expr2tc();
  }

  // Fetch all the indexes
  const idx_record_containert &indexes = array_indexes[mast->base_array_id];
  unsigned int i = 0;

  // Basically, we have to do a linear search of all the indexes to find one
  // that matches the index argument.
  idx_record_containert::const_iterator it;
  for (it = indexes.begin(); it != indexes.end(); ++it, i++)
  {
    const expr2tc &e = it->idx;
    expr2tc e2 = ctx->get(e);
    if (is_nil_expr(e2))
      continue;

    const constant_int2t &intval = to_constant_int2t(e2);
    if (intval.value.is_uint64() && intval.value.to_uint64() == index)
      break;
  }

  if (it == indexes.end())
  {
    // Then this index wasn't modelled in any way.
    return expr2tc();
  }

  // We've found an index; pick its value out, convert back to expr.
  const ast_vect &solver_values =
    array_valuation[mast->base_array_id][mast->array_update_num];
  assert(i < solver_values.size());

  return ctx->get_by_ast(subtype, solver_values[i]);
}

void array_convt::add_array_constraints_for_solving()
{
  join_array_indexes();
  add_new_indexes();
  execute_new_updates();
  apply_new_selects();
  add_array_equalities();
}

void array_convt::push_array_ctx()
{
  // The most important factor in this process is to make sure that new indexes
  // in arrays are accounted for, as everything else is straightforwards. Thus,
  // the procedure is as follows:
  //  * Recompute array relations
  //  * Update indexes accordingly
  //  * Re-encode transitions for newly identified indexes
  //  * Apply array updates
  //  * Tie selects of historical array elements into unbounded selects
  //  * Apply new equalities and update old ones

  // Recomputes array relations, only for the current context level.
  join_array_indexes();

  // Allocate storage for new indexes, populate with variables, and add
  // historical constraints.
  add_new_indexes();

  // Obvious
  execute_new_updates();

  // Bind new selects into existing history in array valuations
  apply_new_selects();

  // Record how many arrays we had when this push occurred.
  num_arrays_history.push_back(array_valuation.size());
}

void array_convt::pop_array_ctx()
{
  // Order of service:
  //  * Erase old array IDs
  //  * Erase old operations
  //  * Erase old indexes
  //  * Erase variable storage

  // CTX level will already have been decremented, we want to erase everything
  // to do with the previous context
  unsigned int target_ctx = ctx->ctx_level + 1;

  // Identify how many arrays we had at the last push, and reset back to that
  // number.
  unsigned int num_arrays = num_arrays_history[ctx->ctx_level];
  num_arrays_history.pop_back();

  // Demolish /all the things/
  array_subtypes.resize(num_arrays);
  array_selects.resize(num_arrays);
  array_updates.resize(num_arrays);
  array_indexes.resize(num_arrays);
  expr_index_map.resize(num_arrays);
  array_relations.resize(num_arrays);
  array_valuation.resize(num_arrays); // terrible terrible damage

  array_equalities.erase(target_ctx); // Erase everything with that idx
  auto &ctx_idx = array_of_vals.get<1>();
  ctx_idx.erase(target_ctx); // Similar
  initial_readers.erase(
    initial_readers.lower_bound(num_arrays), initial_readers.end());

  // Now go through each storage Thing erasing any operations, indexes, or
  // whatever that were added in the old context level.
  for (auto &selects : array_selects)
  {
    auto &ctx_level_idx = selects.get<1>();
    ctx_level_idx.erase(target_ctx);
  }

  for (auto &updates : array_updates)
  {
    auto &ctx_level_idx = updates.get<1>();
    ctx_level_idx.erase(target_ctx);
  }

  for (auto &indexes : array_indexes)
  {
    auto &ctx_level_idx = indexes.get<1>();
    ctx_level_idx.erase(target_ctx);
  }

  for (auto &indexes : expr_index_map)
  {
    auto &ctx_level_idx = indexes.get<1>();
    ctx_level_idx.erase(target_ctx);
  }

  for (auto &relation : array_relations)
  {
    auto &ctx_level_idx = relation.get<1>();
    ctx_level_idx.erase(target_ctx);
  }

  // And now, in an intensely expensive operation, resize all the array value
  // vectors if they've had a change in number of indexes.
  for (unsigned int arrid = 0; arrid < array_updates.size(); arrid++)
  {
    unsigned int num_indexes = array_indexes[arrid].size();
    if (array_valuation[arrid][0].size() != num_indexes)
    {
      // Index size has changed. Resize /all the things/
      for (ast_vect &vec : array_valuation[arrid])
      {
        vec.resize(num_indexes);
      }
    }
  }

  // Uh. Fini?
}

void array_convt::join_array_indexes()
{
  // Identify the set of array ID's that, due to equalities and ITE's, are
  // effectively joined into the same array. For each of these sets, join their
  // indexes.
  // This needs to support transitivity.

  array_relations.resize(array_updates.size());

  // Load the existing set of id's into the groupings vector.

  // Collect together the set of array id's touched by each array id.
  unsigned int arrid = 0;
  for (unsigned int arrid = 0; arrid < array_updates.size(); arrid++)
  {
    touched_array_sett &joined_array_ids = array_relations[arrid];

    for (auto const &update : array_updates[arrid])
    {
      if (update.is_ite)
      {
        if (
          update.u.i.true_arr_ast->base_array_id !=
          update.u.i.false_arr_ast->base_array_id)
        {
          touched_arrayt t;

          t.array_id = update.u.i.true_arr_ast->base_array_id;
          t.ctx_level = ctx->ctx_level;
          joined_array_ids.insert(t);

          t.array_id = update.u.i.false_arr_ast->base_array_id;
          t.ctx_level = ctx->ctx_level;
          joined_array_ids.insert(t);
        }
      }
    }
  }

  for (auto const &equality : array_equalities)
  {
    touched_arrayt t;

    t.array_id = equality.second.arr2_id;
    t.ctx_level = ctx->ctx_level;
    array_relations[equality.second.arr1_id].insert(t);

    t.array_id = equality.second.arr1_id;
    t.ctx_level = ctx->ctx_level;
    array_relations[equality.second.arr2_id].insert(t);
  }

  // K; now compute a fixedpoint joining the sets of things that touch each
  // other.
  bool modified = false;
  do
  {
    modified = false;

    for (auto const &arrset : array_relations)
    {
      for (auto const &touched_arr_rec : arrset)
      {
        // It the other array recorded as touching all the arrays that this one
        // does? Try inserting this set, and see if the size changes. Slightly
        // ghetto, but avoids additional allocations.
        unsigned int original_size =
          array_relations[touched_arr_rec.array_id].size();

        // Attempt insertions, modfiying context level to the current one.
        // This is necessary because this relation needs to not exist after a
        // pop of this operation.
        for (auto const &other_arr_rec : arrset)
        {
          touched_arrayt t = other_arr_rec;
          t.ctx_level = ctx->ctx_level;

          // As array_id index is unique, this will be rejected if it's already
          // recorded, even if the context level is different.
          array_relations[touched_arr_rec.array_id].insert(t);
        }

        if (original_size != array_relations[touched_arr_rec.array_id].size())
          modified = true;
      }
    }
  } while (modified);

  // Right -- now join all ther indexes. This can be optimized, but not now.
  for (arrid = 0; arrid < array_updates.size(); arrid++)
  {
    auto const &arrset = array_relations[arrid];
    for (auto const &touched_arr_rec : arrset)
    {
      // Only juggle indexes for relations that were just encoded
      if (touched_arr_rec.ctx_level != ctx->ctx_level)
        continue;

      // Go through each index of the other array and bake it into the current
      // selected one if it isn't already.
      for (auto const &idx : array_indexes[touched_arr_rec.array_id])
      {
        if (array_indexes[arrid].find(idx.idx) == array_indexes[arrid].end())
        {
          idx_record r;
          r.idx = idx.idx;
          r.ctx_level = ctx->ctx_level;
          array_indexes[arrid].insert(r);
        }
      }
    }
  }

  // Le fin
}

void array_convt::add_new_indexes()
{
  // In the context of a push/pop, we may have collected some new indexes in an
  // array as the result of, well, any array operation. These make their way
  // into the array_indexes store in the following ways:
  //  * Selects: inserted directly by mk_unbounded_select
  //  * Updates: like selects
  //  * ITE's: for same-array-id ITE's, same as updates. However for cross array
  //    id's, join_array_indexes must be called again to re-collate array
  //    relations and join array indexes
  //  * Equalities: like cross-array ITE's
  //
  // So, fetch a list of any new array indexes, and perform the relevant
  // computations for them. We need to apply all the historical operations:
  // ackerman constraints, ite's and updates, as the index might be the same
  // concrete index as another symbolic one.
  //
  // Happily we can just juggle some storage, then use existing functions to
  // operate only on the subset of new indexes.

  // Vector with flags indicating whether we need to re-execute
  std::vector<bool> re_execute;
  std::vector<unsigned int> start_pos;
  unsigned int arrid = 0;
  for (const idx_record_containert &rec : array_indexes)
  {
    auto &ctx_index = rec.get<1>();
    auto pair = ctx_index.equal_range(ctx->ctx_level);

    if (pair.first == pair.second)
    {
      // Nothing new in this ctx level
      re_execute.push_back(false);
      start_pos.push_back(0);
      arrid++;
      continue;
    }

    re_execute.push_back(true);
    start_pos.push_back(expr_index_map[arrid].size());

    // We're guaranteed that each of these indexes are _new_ to this array.
    // Enumerate them, giving them a location in the expr_index_map.
    // NB: if, actually they're not new, insert will fail, safely
    index_map_containert &idx_map = expr_index_map[arrid];
    for (auto &it = pair.first; it != pair.second; it++)
    {
      struct index_map_rec r;
      r.idx = it->idx;
      r.vec_idx = idx_map.size();
      r.ctx_level = ctx->ctx_level;
      idx_map.insert(r);
    }

    arrid++;
  }

  // Now that we've allocated vector index locations, resize the array valuation
  // vector(s) to have storage for that many ast members.
  for (arrid = 0; arrid < array_valuation.size(); arrid++)
  {
    array_update_vect &valuation = array_valuation[arrid];
    unsigned int num_indexes = array_indexes[arrid].size();

    for (ast_vect &vec : valuation)
    {
      assert(
        vec.size() <= num_indexes &&
        "Array valuations should only ever increase in size in a push");
      vec.resize(num_indexes);
    }
  }

  // And now: perform the relevant transitions to populate those new indexes
  // with valuations. Start by populating the initial set of values and applying
  // the initial ackerman constraints to them.

  for (arrid = 0; arrid < array_updates.size(); arrid++)
  {
    if (!re_execute[arrid])
      continue;

    array_update_vect &array_values = array_valuation[arrid];
    smt_sortt subtype = array_subtypes[arrid];

    // Fill inital values with either free variables or the initializer
    array_of_val_containert::nth_index<0>::type &array_num_idx =
      array_of_vals.get<0>();
    auto it = array_num_idx.find(arrid);

    auto reader = initial_readers.find(arrid);

    if (it != array_num_idx.end())
    {
      collate_array_values(
        array_values[0], arrid, 0, subtype, start_pos[arrid], it->value);
    }
    else if (reader != initial_readers.end())
    {
      collate_array_values(
        array_values[0],
        arrid,
        0,
        subtype,
        start_pos[arrid],
        nullptr,
        &reader->second);
    }
    else
    {
      collate_array_values(
        array_values[0], arrid, 0, subtype, start_pos[arrid]);
    }

    // Apply inital ackerman constraints. A reader is a function of the index,
    // so equal indexes already get equal values from it.
    if (reader == initial_readers.end())
      add_initial_ackerman_constraints(
        array_values[0], expr_index_map[arrid], start_pos[arrid]);

    // And finally, re-execute the relevant array transitions
    for (unsigned int i = 0; i < array_updates[arrid].size() - 1; i++)
      execute_array_trans(array_values, arrid, i, subtype, start_pos[arrid]);
  }
}

void array_convt::execute_new_updates()
{
  // Identify new array updates, and execute them.

  for (unsigned int arrid = 0; arrid < array_updates.size(); arrid++)
  {
    smt_sortt subtype = array_subtypes[arrid];
    array_update_containert &updates = array_updates[arrid];
    auto &update_index = updates.get<0>();

    // We need to execute the updates in order. So, use the array update index,
    // walk backwards to the point where the updates in this context start,
    // storing pointers to any updates we find along the way with this context
    // level.

    std::list<const array_witht *> withs;
    auto rit = update_index.begin();
    while (rit != update_index.end())
    {
      if (rit->ctx_level == ctx->ctx_level && !rit->converted)
        withs.push_back(&(*rit));
      else if (rit->ctx_level != UINT_MAX) // ahem
        break;
      rit++;
    }

    if (withs.size() == 0)
      continue;

    // We've identified where to start encoding transitions -- from rit back
    // to the beginning. Go backwards through the iterator, encoding them.
    for (auto const &ptr : withs)
    {
      execute_array_trans(
        array_valuation[arrid], arrid, ptr->update_level - 1, subtype, 0);
      ptr->converted = true;
    }
  }
}

void array_convt::apply_new_selects()
{
  // In the push context procedure, two kinds of new selects have already been
  // encoded. They're ones that either apply to a new index expr (through the
  // use of collate_array_values), and those that apply to new update indexes
  // (through execute_new_updates).
  // That then leaves new selects that apply to previously encoded array
  // values. We can just pick those straight out of the array valuation vector.
  // This could be optimized, but not now.

  for (unsigned int arrid = 0; arrid < array_selects.size(); arrid++)
  {
    array_select_containert &selects = array_selects[arrid];
    // Look up selects by context level
    auto &ctx_level_index = selects.get<1>();
    auto pair = ctx_level_index.equal_range(ctx->ctx_level);

    // No selects?
    if (pair.first == pair.second)
      continue;

    // Go through each of these selects.
    for (auto &it = pair.first; it != pair.second; it++)
    {
      if (it->converted)
        continue;
      it->converted = true;

      // Look up where in the valuation this is.
      auto index_rec = expr_index_map[arrid].find(it->idx);
      smt_astt &dest =
        array_valuation[arrid][it->src_array_update_num][index_rec->vec_idx];

      // OK. We can know that one of the two already-done cases described above
      // have happened, if the current AST pointer is the one from this select.
      // If it isn't one of those cases, it will have been filled with a free
      // value, then constrained as appropriate
      if (dest == it->val)
        continue;

      // Symbol avoidance: if no valuation was given (NULL) then the creator
      // of this index is trying to read directly from the array valuations
      if (!it->val)
      {
        it->val = dest;
      }
      else
      {
        // "Old" code?
        // OK, bind this select in through an equality.
        ctx->assert_ast(dest->eq(ctx, it->val));
      }
    }
  }
}

void array_convt::add_array_equalities()
{
  // Precondition: all constraints have already been added and constrained into
  // the array_valuation vectors. Also that the array ID's being used all share
  // the same indexes.

  // Pick only equalities that have been encoded in the current ctx.
  auto pair = array_equalities.equal_range(ctx->ctx_level);

  for (auto &it = pair.first; it != pair.second; it++)
  {
#ifndef NDEBUG
    assert(array_indexes_are_same(
      array_indexes[it->second.arr1_id], array_indexes[it->second.arr2_id]));
#endif

    add_array_equality(
      it->second.arr1_id,
      it->second.arr2_id,
      it->second.arr1_update_num,
      it->second.arr2_update_num,
      it->second.result);
  }

  // Second phase: look at all past equalities to see whether or not they need
  // to be extended to account for new indexes.
  for (auto const &it : array_equalities)
  {
    // Don't touch equalities we've already done
    if (it.first == ctx->ctx_level)
      continue;

    idx_record_containert &idxs = array_indexes[it.second.arr1_id];
    idx_record_containert::nth_index<1>::type &ctx_level_idx = idxs.get<1>();
    auto pair = ctx_level_idx.equal_range(ctx->ctx_level);

    if (pair.first == pair.second)
      // No indexes added in this context level, no additional constraints
      // required
      continue;

    // Ugh. We need to know how many new indexes there are, and where to start
    // in the array valuation array. So, count them.
    unsigned int ctx_count = 0;
    for (auto &it2 = pair.first; it2 != pair.second; it2++)
      ctx_count++;

    // All the new indexes will have been appended to the vector, so the start
    // pos is the number of elements, minus the ones on the end.
    unsigned int start_pos =
      array_indexes[it.second.arr1_id].size() - ctx_count;

    // There are new indexes; apply equalities.
    add_array_equality(
      it.second.arr1_id,
      it.second.arr2_id,
      it.second.arr1_update_num,
      it.second.arr2_update_num,
      it.second.result,
      start_pos);
  }
}

void array_convt::add_array_equality(
  unsigned int arr1_id,
  unsigned int arr2_id,
  unsigned int arr1_update,
  unsigned int arr2_update,
  smt_astt &result,
  unsigned int start_pos)
{
  // Simply get a handle on two vectors of valuations in array_valuation,
  // and encode an equality.
  const ast_vect &a1 = array_valuation[arr1_id][arr1_update];
  const ast_vect &a2 = array_valuation[arr2_id][arr2_update];

  smt_solver_baset::ast_vec lits;
  assert(start_pos < a1.size());
  for (unsigned int i = start_pos; i < a1.size(); i++)
  {
    lits.push_back(a1[i]->eq(ctx, a2[i]));
  }

  smt_astt conj = ctx->make_n_ary_and(lits);
  assert(result == NULL);
  result = conj;
  return;
}

void array_convt::execute_array_trans(
  array_update_vect &data,
  unsigned int arr,
  unsigned int idx,
  smt_sortt subtype,
  unsigned int start_point)
{
  // Encode the constraints for a particular array update.

  // Steps: First, fill the destination vector with either free variables, or
  // the free variables from selects corresponding to that item.
  // Then apply update or ITE constraints.
  // Then apply equalities between the old and new values.

  // The destination vector: representing the values of each element in the
  // next updated state.
  assert(idx + 1 < data.size());
  ast_vect &dest_data = data[idx + 1];

  // Fill dest_data with ASTs: if a select has been applied for a particular
  // index, then that value is inserted there. Otherwise, a free value is
  // inserted.
  collate_array_values(dest_data, arr, idx + 1, subtype, start_point);

  // Two updates that could have occurred for this array: a simple with, or
  // an ite.
  assert(idx + 1 < array_updates[arr].size());
  const array_with &w = get_array_update(arr, idx + 1);
  if (w.is_ite)
  {
    if (w.u.i.true_arr_ast->base_array_id != w.u.i.false_arr_ast->base_array_id)
    {
      execute_array_joining_ite(
        dest_data,
        arr,
        w.u.i.true_arr_ast,
        w.u.i.false_arr_ast,
        expr_index_map[arr],
        w.u.i.cond,
        subtype,
        start_point);
    }
    else
    {
      unsigned int true_idx = w.u.i.true_arr_ast->array_update_num;
      unsigned int false_idx = w.u.i.false_arr_ast->array_update_num;
      assert(true_idx < idx + 1 && false_idx < idx + 1);
      execute_array_ite(
        dest_data,
        data[true_idx],
        data[false_idx],
        expr_index_map[arr],
        w.u.i.cond,
        start_point);
    }
  }
  else
  {
    execute_array_update(
      dest_data,
      data[w.u.w.src_array_update_num],
      expr_index_map[arr],
      w.idx,
      w.u.w.val,
      start_point);
  }
}

void array_convt::execute_array_update(
  ast_vect &dest_data,
  ast_vect &source_data,
  const index_map_containert &idx_map,
  const expr2tc &idx,
  smt_astt updated_value,
  unsigned int start_point)
{
  // Place a constraint on the updated variable; add equality constraints
  // between the older version and this version.

  // So, the updated element,
  auto it = idx_map.find(idx);
  assert(it != idx_map.end());

  smt_astt update_idx_ast = ctx->convert_ast(idx);
  unsigned int updated_idx = it->vec_idx;

  // Assign in its value. Note that no selects occur agains this data index,
  // they will have been replaced with the update ast when the select was
  // encoded.
  dest_data[updated_idx] = updated_value;

  for (auto const &it2 : idx_map)
  {
    if (it2.vec_idx == updated_idx)
      continue;

    if (it2.vec_idx < start_point)
      continue;

    // Generate an ITE. If the index is nondeterministically equal to the
    // current index, take the updated value, otherwise the original value.
    // This departs from the CBMC implementation, in that they explicitly
    // use implies and ackerman constraints.
    // FIXME: benchmark the two approaches. For now, this is shorter.
    smt_astt cond = update_idx_ast->eq(ctx, ctx->convert_ast(it2.idx));
    smt_astt dest_ite = updated_value->ite(ctx, cond, source_data[it2.vec_idx]);
    ctx->assert_ast(dest_data[it2.vec_idx]->eq(ctx, dest_ite));
  }
}

void array_convt::execute_array_ite(
  ast_vect &dest,
  const ast_vect &true_vals,
  const ast_vect &false_vals,
  const index_map_containert &idx_map,
  smt_astt cond,
  unsigned int start_point)
{
  // Each index value becomes an ITE between each source value.
  for (unsigned int i = start_point; i < idx_map.size(); i++)
  {
    smt_astt updated_elem = true_vals[i]->ite(ctx, cond, false_vals[i]);
    ctx->assert_ast(dest[i]->eq(ctx, updated_elem));
  }
}

void array_convt::execute_array_joining_ite(
  ast_vect &dest,
  unsigned int cur_id,
  const array_ast *true_arr_ast,
  const array_ast *false_arr_ast,
  const index_map_containert &idx_map,
  smt_astt cond,
  smt_sortt subtype,
  unsigned int start_point)
{
  const array_ast *local_ast, *remote_ast;
  bool local_arr_values_are_true = (true_arr_ast->base_array_id == cur_id);
  if (local_arr_values_are_true)
  {
    local_ast = true_arr_ast;
    remote_ast = false_arr_ast;
  }
  else
  {
    local_ast = false_arr_ast;
    remote_ast = true_arr_ast;
  }

  ast_vect selects;
  selects.reserve(array_indexes[cur_id].size());
#ifndef NDEBUG
  assert(array_indexes_are_same(
    array_indexes[cur_id], array_indexes[remote_ast->base_array_id]));
#endif

  for (auto const &elem : array_indexes[remote_ast->base_array_id])
  {
    selects.push_back(mk_unbounded_select(remote_ast, elem.idx, subtype));
  }

  // Now select which values are true or false
  const ast_vect *true_vals, *false_vals;
  if (local_arr_values_are_true)
  {
    true_vals =
      &array_valuation[local_ast->base_array_id][local_ast->array_update_num];
    false_vals = &selects;
  }
  else
  {
    false_vals =
      &array_valuation[local_ast->base_array_id][local_ast->array_update_num];
    true_vals = &selects;
  }

  execute_array_ite(dest, *true_vals, *false_vals, idx_map, cond, start_point);
}

void array_convt::collate_array_values(
  ast_vect &vals,
  unsigned int base_array_id,
  unsigned int array_update_num,
  smt_sortt subtype,
  unsigned int start_point,
  smt_astt init_val,
  const initial_readert *reader)
{
  // IIRC, this translates the history of an array + any selects applied to it,
  // into a vector mapping a particular index to the variable representing the
  // element at that index. XXX more docs.

  const index_map_containert &idx_map = expr_index_map[base_array_id];

  // So, the value vector should be allocated but not initialized,
  assert(vals.size() == idx_map.size());

  // First, make everything null,
  for (unsigned int i = start_point; i < vals.size(); i++)
    vals[i] = nullptr;

  // Get the range of values with this update array num.
  array_select_containert &idxs = array_selects[base_array_id];
  array_select_containert::nth_index<0>::type &array_num_idx = idxs.get<0>();
  auto pair = array_num_idx.equal_range(array_update_num);

  // Now assign in all free variables created as a result of selects.
  for (auto &it = pair.first; it != pair.second; it++)
  {
    auto it2 = idx_map.find(it->idx);
    assert(it2 != idx_map.end());

    if (it2->vec_idx < start_point)
      continue;

    vals[it2->vec_idx] = it->val;
  }

  // Initialize everything else to either a free variable or the initial value.
  if (reader != nullptr)
  {
    // As for an initial value, but read at each index.
    for (auto const &it : idx_map)
    {
      if (it.vec_idx < start_point)
        continue;

      smt_astt init = (*reader)(it.idx);
      if (vals[it.vec_idx] == nullptr)
        vals[it.vec_idx] = init;
      else
        ctx->assert_ast(vals[it.vec_idx]->eq(ctx, init));
    }
  }
  else if (init_val == nullptr)
  {
    // Free variables, except where free variables tied to selects have occurred
    for (auto &val : vals)
    {
      if (val == nullptr)
        val = ctx->mk_fresh(subtype, "collate_array_vals::");
    }
  }
  else
  {
    // We need to assign the initial value in, except where there's already
    // a select/index, in which case we assert that the values are equal.
    for (auto &it : vals)
    {
      if (it == nullptr)
      {
        it = init_val;
      }
      else
      {
        ctx->assert_ast(it->eq(ctx, init_val));
      }
    }
  }

  // Fin.
}

void array_convt::add_initial_ackerman_constraints(
  const ast_vect &vals,
  const index_map_containert &idx_map,
  unsigned int start_point)
{
  // Add ackerman constraints: these state that for each element of an array,
  // where the indexes are equivalent (in the solver), then the value of the
  // elements are equivalent. The cost is quadratic, alas.

  for (auto const &it : idx_map)
  {
    if (it.vec_idx < start_point)
      continue;

    smt_astt outer_idx = ctx->convert_ast(it.idx);
    for (auto const &it2 : idx_map)
    {
      smt_astt inner_idx = ctx->convert_ast(it2.idx);

      // If they're the same idx, they're the same value.
      smt_astt idxeq = outer_idx->eq(ctx, inner_idx);

      smt_astt valeq = vals[it.vec_idx]->eq(ctx, vals[it2.vec_idx]);

      ctx->assert_ast(ctx->mk_implies(idxeq, valeq));
    }
  }
}

smt_astt
array_ast::eq(smt_solver_baset *ctx [[maybe_unused]], smt_astt sym) const
{
  const array_ast *other = array_downcast(sym);
  read = other->read = true;

  if (is_unbounded_array(sort))
  {
    return array_ctx->encode_array_equality(this, other);
  }

  return array_ctx->mk_bounded_array_equality(this, other);
}

void array_ast::assign(smt_solver_baset *ctx [[maybe_unused]], smt_astt sym)
  const
{
  array_ctx->convert_array_assign(this, sym);
}

smt_astt array_ast::update(
  smt_solver_baset *ctx [[maybe_unused]],
  smt_astt value,
  unsigned int idx,
  const expr2tc &idx_expr) const
{
  read = true;
  const expr2tc &idx_resolved =
    is_nil_expr(idx_expr)
      ? constant_int2tc(get_uint_type(sort->get_domain_width()), BigInt(idx))
      : idx_expr;
  return array_ctx->mk_store(this, idx_resolved, value, sort);
}

smt_astt array_ast::select(
  smt_solver_baset *ctx [[maybe_unused]],
  const expr2tc &idx) const
{
  read = true;
  // Look up the array subtype sort. If we're unbounded, use the base array id
  // to do that, otherwise pull the subtype out of an element.
  smt_sortt s;
  if (!array_fields.empty())
    s = array_fields[0]->sort;
  else
    s = array_ctx->array_subtypes[base_array_id];

  return array_ctx->mk_select(this, idx, s);
}

smt_astt array_ast::ite(
  smt_solver_baset *ctx [[maybe_unused]],
  smt_astt cond,
  smt_astt falseop) const
{
  read = array_downcast(falseop)->read = true;
  return array_ctx->array_ite(cond, this, array_downcast(falseop), sort);
}
