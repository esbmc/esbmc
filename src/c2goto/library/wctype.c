#include <ctype.h>
#include <wctype.h>

int nondet_int(void);

/* ASCII characters are classified as by <ctype.h>. The class of any other
 * character depends on the locale, so it is nondeterministic. */
#define WIDE_CLASS(name)                                                       \
  int isw##name(wint_t c)                                                      \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    if (c == WEOF)                                                             \
      return 0;                                                                \
    return (unsigned long)c < 128 ? is##name((int)c) : nondet_int();           \
  }

WIDE_CLASS(alnum)
WIDE_CLASS(alpha)
WIDE_CLASS(blank)
WIDE_CLASS(cntrl)
WIDE_CLASS(graph)
WIDE_CLASS(lower)
WIDE_CLASS(print)
WIDE_CLASS(punct)
WIDE_CLASS(space)
WIDE_CLASS(upper)

/* These two do not depend on the locale (C11 7.30.2.1.5, 7.30.2.1.12). */
int iswdigit(wint_t c)
{
__ESBMC_HIDE:;
  return c >= '0' && c <= '9';
}

int iswxdigit(wint_t c)
{
__ESBMC_HIDE:;
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
         (c >= 'A' && c <= 'F');
}

wint_t towlower(wint_t c)
{
__ESBMC_HIDE:;
  if (c == WEOF || (unsigned long)c < 128)
    return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c;
  return (wint_t)nondet_int();
}

wint_t towupper(wint_t c)
{
__ESBMC_HIDE:;
  if (c == WEOF || (unsigned long)c < 128)
    return c >= 'a' && c <= 'z' ? c - ('a' - 'A') : c;
  return (wint_t)nondet_int();
}
