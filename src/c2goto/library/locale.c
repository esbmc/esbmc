#include <locale.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <wchar.h>

void __ESBMC_havoc_object(void *);
void __VERIFIER_nondet_memory(void *mem, size_t size);

/* One bit per category that may not be in the "C" locale, which every category
 * is in at program startup (C11 7.11.1.1p4). */
static unsigned __esbmc_not_c = 0;

char *setlocale(int category, const char *locale)
{
__ESBMC_HIDE:;
  if (category < 0 || category >= 32)
    return NULL;
  unsigned selected = category == LC_ALL ? ~0u : 1u << category;

  if (locale != NULL)
  {
    // Non-deterministically model success or failure
    _Bool success = nondet_bool();
    if (!success)
      return NULL;

    if (locale[0] == 'C' && locale[1] == '\0')
      __esbmc_not_c &= ~selected;
    else
      __esbmc_not_c |= selected;
  }

  if ((__esbmc_not_c & selected) == 0)
    return "C";

  /* The name of any other locale is implementation-defined, as is the one
   * LC_ALL has once its categories differ. glibc's longest is below 4096. */
  static char name[4096];
  __ESBMC_havoc_object(name);
  __ESBMC_assume(name[0] != '\0');
  name[sizeof(name) - 1] = '\0';
  return name;
}

#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <langinfo.h>
#  include <limits.h>

/* Any string. TEXT holds all that one call returns. */
static char *__esbmc_text_in(char *text, size_t size)
{
__ESBMC_HIDE:;
  size_t start = nondet_ulong();
  __ESBMC_assume(start < size);
  return text + start;
}

static char *__esbmc_any_text(size_t size)
{
__ESBMC_HIDE:;
  __ESBMC_assume(size >= 1);
  char *text = __ESBMC_alloca(size);
  text[size - 1] = 0;
  return text;
}

/* C17 7.11.2.1p8 gives the values of the "C" locale. Those of another are not
 * known, but the decimal point is never empty. */
struct lconv *localeconv(void)
{
__ESBMC_HIDE:;
  static struct lconv conv;
  struct lconv any;
  size_t size = nondet_ulong();
  char *text = __esbmc_not_c ? __esbmc_any_text(size) : NULL;
  if (__esbmc_not_c & 1u << LC_NUMERIC)
  {
    any.decimal_point = __esbmc_text_in(text, size);
    __ESBMC_assume(any.decimal_point[0] != 0);
    any.thousands_sep = __esbmc_text_in(text, size);
    any.grouping = __esbmc_text_in(text, size);
  }
  else
  {
    any.decimal_point = ".";
    any.thousands_sep = any.grouping = "";
  }
  if (__esbmc_not_c & 1u << LC_MONETARY)
  {
    any.int_curr_symbol = __esbmc_text_in(text, size);
    any.currency_symbol = __esbmc_text_in(text, size);
    any.mon_decimal_point = __esbmc_text_in(text, size);
    any.mon_thousands_sep = __esbmc_text_in(text, size);
    any.mon_grouping = __esbmc_text_in(text, size);
    any.positive_sign = __esbmc_text_in(text, size);
    any.negative_sign = __esbmc_text_in(text, size);
  }
  else
  {
    any.int_curr_symbol = any.currency_symbol = "";
    any.mon_decimal_point = any.mon_thousands_sep = any.mon_grouping = "";
    any.positive_sign = any.negative_sign = "";
    any.int_frac_digits = any.frac_digits = CHAR_MAX;
    any.p_cs_precedes = any.p_sep_by_space = any.p_sign_posn = CHAR_MAX;
    any.n_cs_precedes = any.n_sep_by_space = any.n_sign_posn = CHAR_MAX;
    any.int_p_cs_precedes = any.int_p_sep_by_space = CHAR_MAX;
    any.int_n_cs_precedes = any.int_n_sep_by_space = CHAR_MAX;
    any.int_p_sign_posn = any.int_n_sign_posn = CHAR_MAX;
  }
  conv = any;
  return &conv;
}

/* The text of an item, such as the name of a day or of the character set, is
 * up to the implementation even in the "C" locale. */
char *nl_langinfo(nl_item item)
{
__ESBMC_HIDE:;
  return __esbmc_any_text(nondet_ulong());
}
#endif

static _Bool __esbmc_collates_as_c(void)
{
__ESBMC_HIDE:;
  return (__esbmc_not_c & 1u << LC_COLLATE) == 0;
}

/* The order of the "C" locale is that of strcmp. Any other is unknown, but no
 * string differs from itself. */
int strcoll(const char *s1, const char *s2)
{
__ESBMC_HIDE:;
  int order = strcmp(s1, s2);
  return order == 0 || __esbmc_collates_as_c() ? order : nondet_int();
}

size_t strxfrm(char *dst, const char *src, size_t n)
{
__ESBMC_HIDE:;
  size_t len = strlen(src);
  if (__esbmc_collates_as_c())
  {
    if (len < n)
    {
      memcpy(dst, src, len + 1);
      return len;
    }
  }
  else
  {
    len = nondet_ulong();
    __ESBMC_assume(len <= PTRDIFF_MAX);
  }
  // C17 7.24.4.5p3: if it does not fit, the contents are indeterminate. All N
  // bytes, as writing an array of that size needs no loop.
  if (n)
    __VERIFIER_nondet_memory(dst, n);
  if (len < n)
    dst[len] = '\0';
  return len;
}

/* As strcoll and strxfrm. */
int wcscoll(const wchar_t *s1, const wchar_t *s2)
{
__ESBMC_HIDE:;
  int order = wcscmp(s1, s2);
  return order == 0 || __esbmc_collates_as_c() ? order : nondet_int();
}

size_t wcsxfrm(wchar_t *dst, const wchar_t *src, size_t n)
{
__ESBMC_HIDE:;
  size_t len = wcslen(src);
  if (__esbmc_collates_as_c())
  {
    if (len < n)
    {
      wcscpy(dst, src);
      return len;
    }
  }
  else
  {
    len = nondet_ulong();
    __ESBMC_assume(len <= PTRDIFF_MAX / sizeof(wchar_t));
  }
  if (n)
    __VERIFIER_nondet_memory(dst, n * sizeof(wchar_t));
  if (len < n)
    dst[len] = 0;
  return len;
}
