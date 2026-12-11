// LOOK AT <util/message/format.h> FOR MORE INFO ABOUT
// WHAT THIS FILE IS ABOUT!!!

#ifndef ESBMC_FORMATS_START_ASSERTION
#  error Do not include this header directly, use <util/message/format.h>
#endif

// symbol Specialization
#include <util/symtab/symbol.h>
template <>
struct fmt::formatter<symbolt> : esbmc_unformatted_parse
{
  // This will teach fmt how to convert irep_idt into a str.
  template <typename FormatContext>
  auto format(const symbolt &p, FormatContext &ctx) const
  {
    std::ostringstream oss;
    p.show(oss);
    return fmt::format_to(ctx.out(), "{}", oss.str());
  }
};
