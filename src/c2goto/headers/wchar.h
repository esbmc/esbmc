#ifndef __ESBMC_WCHAR_H
#define __ESBMC_WCHAR_H

#define __need_size_t
#define __need_wchar_t
#define __need_wint_t
#define __need_NULL
#include <__esbmc/stddefs.h>
#include <stddef.h>
#include <stdarg.h> /* va_list, for vswprintf */

// Conversion state for the multibyte routines. The models below never leave
// the initial state -- they do not implement a shift encoding -- so a single
// flag is the whole representation.
//
// C11 7.28 has <uchar.h> define mbstate_t too, and the C++ model of <uchar.h>
// forwards to the C library's copy, so both can reach one translation unit.
// Honour every libc's guard and set them all, so whichever header comes
// second stands down.
//
// The UCRT has no such guard: corecrt.h typedefs mbstate_t unconditionally,
// and every unshadowed UCRT header drags corecrt.h in. There is no race to
// win there, so defer to it -- as headers/corecrt_math.h already does.
#if __has_include(<corecrt.h>)
#  include <corecrt.h>
#elif !defined(__mbstate_t_defined) /* glibc */ &&                             \
  !defined(_MBSTATE_T) /* Darwin */ &&                                         \
  !defined(_MBSTATE_T_DECLARED) /* BSD */ &&                                   \
  !defined(__DEFINED_mbstate_t) /* musl */
#  define __mbstate_t_defined 1
#  define _MBSTATE_T
#  define _MBSTATE_T_DECLARED
#  define __DEFINED_mbstate_t
typedef struct
{
  int __count;
} mbstate_t;
#endif

#ifndef WEOF
#  define WEOF ((wint_t)-1)
#endif

// Take the limits from the target. <stdint.h> guards its own copies the same
// way, so a literal here would win on include order and disagree with wchar_t.
#ifndef WCHAR_MAX
#  define WCHAR_MAX __WCHAR_MAX__
#endif
#ifndef WCHAR_MIN
#  if L'\0' - 1 > 0
#    define WCHAR_MIN (L'\0' + 0)
#  else
#    define WCHAR_MIN (-WCHAR_MAX - 1)
#  endif
#endif

__ESBMC_C_CPP_BEGIN

// Only the routines with a model in library/wchar.c are declared. Declaring a
// mutating routine without one would be worse than leaving it out: the call
// would return nondet and write nothing, so a later read of the destination
// sees stale data and can be proved correct when it is not. Add the rest here
// alongside their models.
size_t wcslen(const wchar_t *s);
int wcscmp(const wchar_t *s1, const wchar_t *s2);
int wcsncmp(const wchar_t *s1, const wchar_t *s2, size_t n);
wchar_t *wcscpy(wchar_t *dst, const wchar_t *src);
wchar_t *wcsncpy(wchar_t *dst, const wchar_t *src, size_t n);
wchar_t *wcscat(wchar_t *dst, const wchar_t *src);
wchar_t *wcschr(const wchar_t *s, wchar_t c);
wchar_t *wcsrchr(const wchar_t *s, wchar_t c);
wchar_t *wcspbrk(const wchar_t *s, const wchar_t *accept);
wchar_t *wcsstr(const wchar_t *haystack, const wchar_t *needle);
int wmemcmp(const wchar_t *s1, const wchar_t *s2, size_t n);
wchar_t *wmemcpy(wchar_t *dst, const wchar_t *src, size_t n);
wchar_t *wmemmove(wchar_t *dst, const wchar_t *src, size_t n);
wchar_t *wmemset(wchar_t *s, wchar_t c, size_t n);
wchar_t *wmemchr(const wchar_t *s, wchar_t c, size_t n);
size_t wcsnlen(const wchar_t *s, size_t maxlen);
size_t wcsspn(const wchar_t *s, const wchar_t *accept);
size_t wcscspn(const wchar_t *s, const wchar_t *reject);
wchar_t *wcsncat(wchar_t *dst, const wchar_t *src, size_t n);
wchar_t *wcstok(wchar_t *str, const wchar_t *delim, wchar_t **saveptr);
wchar_t *wcsdup(const wchar_t *s);
int wcscasecmp(const wchar_t *s1, const wchar_t *s2);
int wcsncasecmp(const wchar_t *s1, const wchar_t *s2, size_t n);
wchar_t *wcpcpy(wchar_t *dst, const wchar_t *src);
wchar_t *wcpncpy(wchar_t *dst, const wchar_t *src, size_t n);
int wcscoll(const wchar_t *s1, const wchar_t *s2);
size_t wcsxfrm(wchar_t *dst, const wchar_t *src, size_t n);
long wcstol(const wchar_t *s, wchar_t **end, int base);
long long wcstoll(const wchar_t *s, wchar_t **end, int base);
unsigned long wcstoul(const wchar_t *s, wchar_t **end, int base);
unsigned long long wcstoull(const wchar_t *s, wchar_t **end, int base);
float wcstof(const wchar_t *s, wchar_t **end);
double wcstod(const wchar_t *s, wchar_t **end);
long double wcstold(const wchar_t *s, wchar_t **end);
int mbsinit(const mbstate_t *ps);
size_t mbrtowc(wchar_t *pwc, const char *s, size_t n, mbstate_t *ps);
size_t mbrlen(const char *s, size_t n, mbstate_t *ps);
size_t wcrtomb(char *s, wchar_t wc, mbstate_t *ps);
size_t mbsrtowcs(wchar_t *dst, const char **src, size_t n, mbstate_t *ps);
size_t wcsrtombs(char *dst, const wchar_t **src, size_t n, mbstate_t *ps);
wint_t btowc(int c);
int wctob(wint_t c);

/* C11 7.29.2.3/7.29.2.7. The format is not interpreted: ESBMC's printf
 * modelling (goto_convertt::do_printf, printf_kindt) covers the narrow family
 * only, so the models over-approximate by writing nondet wide characters. That
 * keeps the destination written rather than stale, which is what the rule above
 * is protecting; a caller needing exact contents wants the narrow snprintf. */
int swprintf(wchar_t *ws, size_t len, const wchar_t *format, ...);
int vswprintf(wchar_t *ws, size_t len, const wchar_t *format, va_list arg);

/* As glibc declares FILE here. <stdio.h> completes the type. */
#if !defined(__FILE_defined) && !defined(__DEFINED_FILE)
#  define __FILE_defined 1
#  define __DEFINED_FILE
typedef struct _IO_FILE FILE;
#endif
struct tm;

wint_t fgetwc(FILE *stream);
wint_t getwc(FILE *stream);
wint_t getwchar(void);
wchar_t *fgetws(wchar_t *s, int n, FILE *stream);
wint_t fputwc(wchar_t c, FILE *stream);
wint_t putwc(wchar_t c, FILE *stream);
wint_t putwchar(wchar_t c);
int fputws(const wchar_t *s, FILE *stream);
wint_t ungetwc(wint_t c, FILE *stream);
int fwide(FILE *stream, int mode);
size_t wcsftime(
  wchar_t *s,
  size_t maxsize,
  const wchar_t *format,
  const struct tm *timeptr);

__ESBMC_C_CPP_END

#endif
