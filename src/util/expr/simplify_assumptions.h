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

  /// Rewrites an expression onto the basis the source's conditions are in,
  /// so a symbol that copies another is looked up as that other.
  using canonicalt = std::function<void(expr2tc &)>;

  simplify_assumptions(const sourcet &source, const canonicalt &canonical)
    : previous(current), previous_canonical(current_canonical)
  {
    current = &source;
    current_canonical = &canonical;
  }

  ~simplify_assumptions()
  {
    current = previous;
    current_canonical = previous_canonical;
  }

  static void canonicalise(expr2tc &e)
  {
    if (current_canonical)
      (*current_canonical)(e);
  }

  /// The live conditions, and \p cond besides, on the same canonical basis.
  explicit simplify_assumptions(const expr2tc &cond)
    : previous(current), previous_canonical(current_canonical)
  {
    expr2tc canonical = cond;
    canonicalise(canonical);
    extended = [canonical, outer = current](const visitort &visit) {
      visit(canonical);
      if (outer)
        (*outer)(visit);
    };
    current = &extended;
  }

  /// Only the live conditions that \p keep accepts.
  explicit simplify_assumptions(bool (*keep)(const expr2tc &))
    : previous(current), previous_canonical(current_canonical)
  {
    extended = [keep, outer = current](const visitort &visit) {
      if (outer)
        (*outer)([&](const expr2tc &cond) {
          if (keep(cond))
            visit(cond);
        });
    };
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
  static thread_local const canonicalt *current_canonical;
  const sourcet *previous;
  const canonicalt *previous_canonical;
  sourcet extended;
};
