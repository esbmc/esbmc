// LOOK AT <util/message/format.h> FOR MORE INFO ABOUT
// WHAT THIS FILE IS ABOUT!!!

#ifndef ESBMC_FORMATS_START_ASSERTION
#  error Do not include this header directly, use <util/message/format.h>
#endif

// type2t Specialization
#include <irep2/irep2.h>
template <>
struct fmt::formatter<type2t> : esbmc_unformatted_parse
{
  // This will teach fmt how to convert irep_idt into a str.
  template <typename FormatContext>
  auto format(const type2t &p, FormatContext &ctx) const
  {
    return fmt::format_to(ctx.out(), "{}", p.pretty(0));
  }
};
