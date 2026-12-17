// LOOK AT <util/message/format.h> FOR MORE INFO ABOUT
// WHAT THIS FILE IS ABOUT!!!

#ifndef ESBMC_FORMATS_START_ASSERTION
#  error Do not include this header directly, use <util/message/format.h>
#endif

// exprt Specialization
#include <util/irep/expr.h>
template <>
struct fmt::formatter<exprt> : esbmc_unformatted_parse
{
  // This will teach fmt how to convert exprt into a str.
  template <typename FormatContext>
  auto format(const exprt &p, FormatContext &ctx) const
  {
    return fmt::format_to(ctx.out(), "{}", p.pretty(0));
  }
};
