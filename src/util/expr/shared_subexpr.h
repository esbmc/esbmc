#ifndef ESBMC_UTIL_EXPR_SHARED_SUBEXPR_H
#define ESBMC_UTIL_EXPR_SHARED_SUBEXPR_H

#include <irep2/irep2.h>

#include <functional>
#include <string>

/// Text of @p e from @p print. A subexpression that has several parents and
/// whose tree form has at least @p min_tree_size nodes is printed once, as a
/// `$shared<k>` definition after the text, and named where it occurs. Printing
/// the tree form of a propagated array store chain is exponential in the
/// store count; with this the text is linear.
std::string print_with_shared_subexprs(
  const expr2tc &e,
  const std::function<std::string(const expr2tc &)> &print,
  size_t min_tree_size = 64);

#endif
