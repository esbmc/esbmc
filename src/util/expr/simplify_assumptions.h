#pragma once

#include <functional>
#include <irep2/irep2.h>

/// Conditions the simplifier may assume while a scope of this class is live. A
/// rewrite that uses them is valid only where they hold, so the scope must
/// cover only an expression evaluated under them (plan §16, Q6).
class simplify_assumptions
{
public:
  using visitort = std::function<void(const expr2tc &)>;
  using sourcet = std::function<void(const visitort &)>;

  explicit simplify_assumptions(const sourcet &source) : previous(current)
  {
    current = &source;
  }

  ~simplify_assumptions()
  {
    current = previous;
  }

  /// The live conditions, and \p cond besides.
  explicit simplify_assumptions(const expr2tc &cond)
    : previous(current),
      extended([cond, outer = current](const visitort &visit) {
        visit(cond);
        if (outer)
          (*outer)(visit);
      })
  {
    current = &extended;
  }

  simplify_assumptions(const simplify_assumptions &) = delete;
  simplify_assumptions &operator=(const simplify_assumptions &) = delete;

  /// Pass each assumed condition to \p visit; none when no scope is live.
  static void for_each(const visitort &visit)
  {
    if (current)
      (*current)(visit);
  }

private:
  static thread_local const sourcet *current;
  const sourcet *previous;
  sourcet extended;
};
