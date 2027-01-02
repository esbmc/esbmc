#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <wchar.h>
#include <wctype.h>

// Wide-character models. Each mirrors the narrow-character model in string.c:
// a plain loop, so the bodies are exact rather than nondet and a caller that
// reads the destination afterwards sees what was written.

size_t wcslen(const wchar_t *s)
{
__ESBMC_HIDE:;
  size_t len = 0;
  while (s[len] != 0)
    len++;
  return len;
}

int wcscmp(const wchar_t *s1, const wchar_t *s2)
{
__ESBMC_HIDE:;
  size_t i = 0;
  while (s1[i] != 0 && s1[i] == s2[i])
    i++;
  if (s1[i] == s2[i])
    return 0;
  return s1[i] < s2[i] ? -1 : 1;
}

int wcsncmp(const wchar_t *s1, const wchar_t *s2, size_t n)
{
__ESBMC_HIDE:;
  size_t i = 0;
  while (i < n && s1[i] != 0 && s1[i] == s2[i])
    i++;
  if (i == n || s1[i] == s2[i])
    return 0;
  return s1[i] < s2[i] ? -1 : 1;
}

wchar_t *wcscpy(wchar_t *dst, const wchar_t *src)
{
__ESBMC_HIDE:;
  size_t i = 0;
  while (src[i] != 0)
  {
    dst[i] = src[i];
    i++;
  }
  dst[i] = 0;
  return dst;
}

wchar_t *wcsncpy(wchar_t *dst, const wchar_t *src, size_t n)
{
__ESBMC_HIDE:;
  size_t i = 0;
  while (i < n && src[i] != 0)
  {
    dst[i] = src[i];
    i++;
  }
  // strncpy pads the remainder with nulls, and so does wcsncpy.
  while (i < n)
  {
    dst[i] = 0;
    i++;
  }
  return dst;
}

wchar_t *wcscat(wchar_t *dst, const wchar_t *src)
{
__ESBMC_HIDE:;
  size_t d = wcslen(dst);
  size_t i = 0;
  while (src[i] != 0)
  {
    dst[d + i] = src[i];
    i++;
  }
  dst[d + i] = 0;
  return dst;
}

wchar_t *wcschr(const wchar_t *s, wchar_t c)
{
__ESBMC_HIDE:;
  size_t i = 0;
  while (s[i] != 0)
  {
    if (s[i] == c)
      return (wchar_t *)&s[i];
    i++;
  }
  // The terminator is part of the string for search purposes.
  return c == 0 ? (wchar_t *)&s[i] : (wchar_t *)0;
}

wchar_t *wcsrchr(const wchar_t *s, wchar_t c)
{
__ESBMC_HIDE:;
  const wchar_t *found = (const wchar_t *)0;
  size_t i = 0;
  while (s[i] != 0)
  {
    if (s[i] == c)
      found = &s[i];
    i++;
  }
  if (c == 0)
    return (wchar_t *)&s[i];
  return (wchar_t *)found;
}

wchar_t *wcspbrk(const wchar_t *s, const wchar_t *accept)
{
__ESBMC_HIDE:;
  for (size_t i = 0; s[i] != 0; i++)
    for (size_t j = 0; accept[j] != 0; j++)
      if (s[i] == accept[j])
        return (wchar_t *)&s[i];
  return (wchar_t *)0;
}

wchar_t *wcsstr(const wchar_t *haystack, const wchar_t *needle)
{
__ESBMC_HIDE:;
  size_t i = 0;
  do
  {
    size_t j = 0;
    while (needle[j] != 0 && haystack[i + j] == needle[j])
      j++;
    if (needle[j] == 0)
      return (wchar_t *)&haystack[i];
  } while (haystack[i++] != 0);
  return (wchar_t *)0;
}

int wmemcmp(const wchar_t *s1, const wchar_t *s2, size_t n)
{
__ESBMC_HIDE:;
  for (size_t i = 0; i < n; i++)
    if (s1[i] != s2[i])
      return s1[i] < s2[i] ? -1 : 1;
  return 0;
}

wchar_t *wmemcpy(wchar_t *dst, const wchar_t *src, size_t n)
{
__ESBMC_HIDE:;
  for (size_t i = 0; i < n; i++)
    dst[i] = src[i];
  return dst;
}

wchar_t *wmemmove(wchar_t *dst, const wchar_t *src, size_t n)
{
__ESBMC_HIDE:;
  // Copy in the direction that survives an overlap.
  if (dst < src)
  {
    for (size_t i = 0; i < n; i++)
      dst[i] = src[i];
  }
  else
  {
    for (size_t i = n; i > 0; i--)
      dst[i - 1] = src[i - 1];
  }
  return dst;
}

wchar_t *wmemset(wchar_t *s, wchar_t c, size_t n)
{
__ESBMC_HIDE:;
  for (size_t i = 0; i < n; i++)
    s[i] = c;
  return s;
}

wchar_t *wmemchr(const wchar_t *s, wchar_t c, size_t n)
{
__ESBMC_HIDE:;
  for (size_t i = 0; i < n; i++)
    if (s[i] == c)
      return (wchar_t *)&s[i];
  return (wchar_t *)0;
}

size_t wcsnlen(const wchar_t *s, size_t maxlen)
{
__ESBMC_HIDE:;
  size_t len = 0;
  while (len < maxlen && s[len] != 0)
    len++;
  return len;
}

size_t wcsspn(const wchar_t *s, const wchar_t *accept)
{
__ESBMC_HIDE:;
  size_t i = 0;
  while (s[i] != 0 && wcschr(accept, s[i]) != 0)
    i++;
  return i;
}

size_t wcscspn(const wchar_t *s, const wchar_t *reject)
{
__ESBMC_HIDE:;
  size_t i = 0;
  while (s[i] != 0 && wcschr(reject, s[i]) == 0)
    i++;
  return i;
}

wchar_t *wcsncat(wchar_t *dst, const wchar_t *src, size_t n)
{
__ESBMC_HIDE:;
  size_t len = wcsnlen(src, n);
  wchar_t *end = dst + wcslen(dst);
  wmemcpy(end, src, len);
  end[len] = 0;
  return dst;
}

/* As in glibc, *saveptr is left at the end of the string after the last token.
 */
wchar_t *wcstok(wchar_t *str, const wchar_t *delim, wchar_t **saveptr)
{
__ESBMC_HIDE:;
  if (str == 0)
    str = *saveptr;
  str += wcsspn(str, delim);
  wchar_t *end = str + wcscspn(str, delim);
  *saveptr = *end != 0 ? end + 1 : end;
  if (end == str)
    return (wchar_t *)0;
  *end = 0;
  return str;
}

wchar_t *wcsdup(const wchar_t *s)
{
__ESBMC_HIDE:;
  size_t n = wcslen(s) + 1;
  wchar_t *copy = malloc(n * sizeof(wchar_t));
  return copy == 0 ? copy : wmemcpy(copy, s, n);
}

/* As strcasecmp. towlower() may give any result outside ASCII, but a character
 * equals itself. */
static _Bool __esbmc_same_letter(wchar_t a, wchar_t b)
{
__ESBMC_HIDE:;
  return a == b || towlower(a) == towlower(b);
}

int wcsncasecmp(const wchar_t *s1, const wchar_t *s2, size_t n)
{
__ESBMC_HIDE:;
  size_t i = 0;
  while (i < n && s1[i] != 0 && __esbmc_same_letter(s1[i], s2[i]))
    i++;
  if (i == n || s1[i] == s2[i])
    return 0;
  return towlower(s1[i]) < towlower(s2[i]) ? -1 : 1;
}

int wcscasecmp(const wchar_t *s1, const wchar_t *s2)
{
__ESBMC_HIDE:;
  return wcsncasecmp(s1, s2, (size_t)-1);
}

/* As wcscpy and wcsncpy, but these return the end of the copy. */
wchar_t *wcpcpy(wchar_t *dst, const wchar_t *src)
{
__ESBMC_HIDE:;
  return wcscpy(dst, src) + wcslen(src);
}

wchar_t *wcpncpy(wchar_t *dst, const wchar_t *src, size_t n)
{
__ESBMC_HIDE:;
  return wcsncpy(dst, src, n) + wcsnlen(src, n);
}

/* The narrow form of SRC. No wide character beyond ASCII is part of a number.
 */
static void __esbmc_narrow(char *dst, const wchar_t *src)
{
__ESBMC_HIDE:;
  size_t i = 0;
  do
    dst[i] = src[i] >= 0 && src[i] <= 127 ? (char)src[i] : '?';
  while (src[i++] != 0);
}

/* C11 7.29.4.1: as strtod and strtol, but for a wide string. */
#define WCSTO_DEF(type, signature, conversion)                                 \
  type signature                                                               \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    char copy[wcslen(s) + 1];                                                  \
    __esbmc_narrow(copy, s);                                                   \
    char *stop = copy;                                                         \
    type value = conversion;                                                   \
    if (end)                                                                   \
      *end = (wchar_t *)s + (stop - copy);                                     \
    return value;                                                              \
  }

WCSTO_DEF(
  long,
  wcstol(const wchar_t *s, wchar_t **end, int base),
  strtol(copy, &stop, base))
WCSTO_DEF(
  long long,
  wcstoll(const wchar_t *s, wchar_t **end, int base),
  strtoll(copy, &stop, base))
WCSTO_DEF(
  unsigned long,
  wcstoul(const wchar_t *s, wchar_t **end, int base),
  strtoul(copy, &stop, base))
WCSTO_DEF(
  unsigned long long,
  wcstoull(const wchar_t *s, wchar_t **end, int base),
  strtoull(copy, &stop, base))
WCSTO_DEF(float, wcstof(const wchar_t *s, wchar_t **end), strtof(copy, &stop))
WCSTO_DEF(double, wcstod(const wchar_t *s, wchar_t **end), strtod(copy, &stop))
WCSTO_DEF(
  long double,
  wcstold(const wchar_t *s, wchar_t **end),
  strtold(copy, &stop))

#undef WCSTO_DEF

int mbsinit(const mbstate_t *ps)
{
__ESBMC_HIDE:;
  // A null pointer denotes the initial state, and the model never leaves it.
  // Read the object representation rather than a member: mbstate_t's layout is
  // implementation-defined, and the UCRT's struct _Mbstatet -- which this
  // header defers to on Windows -- shares no member name with the fallback
  // declared for the other libcs. A zero-valued mbstate_t always describes an
  // initial conversion state (C11 7.29.1).
  if (ps == 0)
    return 1;
  const unsigned char *state = (const unsigned char *)ps;
  for (size_t i = 0; i < sizeof(mbstate_t); i++)
    if (state[i] != 0)
      return 0;
  return 1;
}

/* C17 7.29.6: as mbtowc and wctomb in stdlib.c, so a character is one byte and
 * the state is always the initial one. */
size_t mbrtowc(wchar_t *pwc, const char *s, size_t n, mbstate_t *ps)
{
__ESBMC_HIDE:;
  if (!s)
    return 0;
  if (!n)
    return (size_t)-2;
  return (size_t)mbtowc(pwc, s, n);
}

size_t mbrlen(const char *s, size_t n, mbstate_t *ps)
{
__ESBMC_HIDE:;
  return mbrtowc(NULL, s, n, ps);
}

size_t wcrtomb(char *s, wchar_t wc, mbstate_t *ps)
{
__ESBMC_HIDE:;
  return s ? (size_t)wctomb(s, wc) : 1;
}

/* With a DST, *SRC is set to the first character that is not converted, or to
 * a null pointer after the end of the string. */
size_t mbsrtowcs(wchar_t *dst, const char **src, size_t n, mbstate_t *ps)
{
__ESBMC_HIDE:;
  const char *s = *src;
  size_t i = 0;
  for (; !dst || i < n; i++)
  {
    wchar_t c;
    if (mbtowc(&c, s + i, 1) < 0)
    {
      if (dst)
        *src = s + i;
      return (size_t)-1;
    }
    if (dst)
      dst[i] = c;
    if (!c)
      break;
  }
  if (dst)
    *src = i < n ? NULL : s + i;
  return i;
}

size_t wcsrtombs(char *dst, const wchar_t **src, size_t n, mbstate_t *ps)
{
__ESBMC_HIDE:;
  const wchar_t *s = *src;
  size_t i = 0;
  for (; !dst || i < n; i++)
  {
    char c;
    if (wctomb(&c, s[i]) < 0)
    {
      if (dst)
        *src = s + i;
      return (size_t)-1;
    }
    if (dst)
      dst[i] = c;
    if (!c)
      break;
  }
  if (dst)
    *src = i < n ? NULL : s + i;
  return i;
}

wint_t btowc(int c)
{
__ESBMC_HIDE:;
  if (c == EOF)
    return WEOF;
  if ((unsigned char)c < 128)
    return (unsigned char)c;
  wint_t wide = (wint_t)nondet_int();
  __ESBMC_assume(wide == WEOF || wide >= 128);
  return wide;
}

int wctob(wint_t c)
{
__ESBMC_HIDE:;
  if (c < 128)
    return (int)c;
  int byte = nondet_int();
  __ESBMC_assume(byte == EOF || (c != WEOF && byte >= 128 && byte <= 255));
  return byte;
}

/* swprintf/vswprintf over-approximate: every wide character the destination can
 * hold is havocked, and on success the result is terminated within len. See the
 * note in headers/wchar.h for why the format is not interpreted. */
int vswprintf(wchar_t *ws, size_t len, const wchar_t *format, va_list arg)
{
__ESBMC_HIDE:;
  for (size_t i = 0; i < len; i++)
    ws[i] = (wchar_t)nondet_int();
  int r = nondet_int();
  __ESBMC_assume(r < (int)len);
  if (r >= 0)
    ws[r] = 0;
  return r;
}

int swprintf(wchar_t *ws, size_t len, const wchar_t *format, ...)
{
__ESBMC_HIDE:;
  va_list arg;
  va_start(arg, format);
  int r = vswprintf(ws, len, format, arg);
  va_end(arg);
  return r;
}

/* C17 7.29.3.1: the next wide character of a stream, or WEOF. */
static wint_t __esbmc_read_wide_character(void)
{
__ESBMC_HIDE:;
  if (nondet_bool())
    return WEOF;
  wint_t c = (wint_t)(wchar_t)nondet_int();
  __ESBMC_assume(c != WEOF);
  return c;
}

wint_t fgetwc(FILE *stream)
{
__ESBMC_HIDE:;
  return __esbmc_read_wide_character();
}

wint_t getwc(FILE *stream)
{
__ESBMC_HIDE:;
  return __esbmc_read_wide_character();
}

wint_t getwchar(void)
{
__ESBMC_HIDE:;
  return __esbmc_read_wide_character();
}

/* C17 7.29.3.2: at most n - 1 wide characters, a newline kept. At the end of
 * the file the array is unchanged when no character was read. */
wchar_t *fgetws(wchar_t *s, int n, FILE *stream)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    stream != NULL, "the pointer to a file object must be a valid argument");
  if (n <= 0)
    return NULL;
  int i = 0;
  while (i < n - 1)
  {
    wint_t c = __esbmc_read_wide_character();
    if (c == WEOF)
    {
      if (i == 0)
        return NULL;
      break;
    }
    s[i++] = (wchar_t)c;
    if (c == L'\n')
      break;
  }
  s[i] = 0;
  return s;
}

/* The narrow functions set the error indicator of the stream and errno. */
wint_t fputwc(wchar_t c, FILE *stream)
{
__ESBMC_HIDE:;
  return fputc('?', stream) == EOF ? WEOF : (wint_t)c;
}

wint_t putwc(wchar_t c, FILE *stream)
{
__ESBMC_HIDE:;
  return fputwc(c, stream);
}

wint_t putwchar(wchar_t c)
{
__ESBMC_HIDE:;
  return nondet_bool() ? WEOF : (wint_t)c;
}

int fputws(const wchar_t *s, FILE *stream)
{
__ESBMC_HIDE:;
  (void)wcslen(s);
  return fputs("", stream);
}

wint_t ungetwc(wint_t c, FILE *stream)
{
__ESBMC_HIDE:;
  return c == WEOF || nondet_bool() ? WEOF : c;
}

/* C17 7.29.3.5: the sign tells the orientation of the stream, which a positive
 * or negative mode sets only where there is none yet. */
int fwide(FILE *stream, int mode)
{
__ESBMC_HIDE:;
  int orientation = nondet_int();
  __ESBMC_assume(mode == 0 || orientation != 0);
  return orientation;
}

/* C17 7.29.5.1: the format is not interpreted, and the characters past the
 * terminating one are havocked too, as by vswprintf. */
size_t wcsftime(
  wchar_t *s,
  size_t maxsize,
  const wchar_t *format,
  const struct tm *timeptr)
{
__ESBMC_HIDE:;
  __ESBMC_assert(format != NULL, "wcsftime format must not be NULL");
  __ESBMC_assert(timeptr != NULL, "wcsftime timeptr must not be NULL");
  if (maxsize == 0)
    return 0;
  for (size_t i = 0; i < maxsize; i++)
    s[i] = (wchar_t)nondet_int();
  size_t result = nondet_uint();
  __ESBMC_assume(result < maxsize);
  if (result > 0)
  {
    __ESBMC_assume(s[0] != 0);
    s[result] = 0;
  }
  return result;
}
