// LOOK AT <util/message/format.h> FOR MORE INFO ABOUT
// WHAT THIS FILE IS ABOUT!!!

#ifndef ESBMC_FORMATS_START_ASSERTION
#  error Do not include this header directly, use <util/message/format.h>
#endif

// irep_idt Specialization
#include <util/irep/irep.h>
template <>
struct fmt::formatter<irep_idt> : esbmc_unformatted_parse
{
  // This will teach fmt how to convert irep_idt into a str.
  template <typename FormatContext>
  auto format(const irep_idt &p, FormatContext &ctx) const
  {
    return fmt::format_to(ctx.out(), "{}", p.as_string());
  }
};
