#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <stdarg.h>
#  include <stdlib.h>

/* The functions of <err.h> and glibc's <error.h> print a message, which is not
 * modelled. err(), errx(), verr() and verrx() then exit, and so do error() and
 * error_at_line() unless the status is zero. */

void err(int status, const char *format, ...)
{
__ESBMC_HIDE:;
  exit(status);
}

void errx(int status, const char *format, ...)
{
__ESBMC_HIDE:;
  exit(status);
}

void verr(int status, const char *format, va_list arguments)
{
__ESBMC_HIDE:;
  exit(status);
}

void verrx(int status, const char *format, va_list arguments)
{
__ESBMC_HIDE:;
  exit(status);
}

void warn(const char *format, ...)
{
__ESBMC_HIDE:;
}

void warnx(const char *format, ...)
{
__ESBMC_HIDE:;
}

void vwarn(const char *format, va_list arguments)
{
__ESBMC_HIDE:;
}

void vwarnx(const char *format, va_list arguments)
{
__ESBMC_HIDE:;
}

void error(int status, int errnum, const char *format, ...)
{
__ESBMC_HIDE:;
  if (status != 0)
    exit(status);
}

void error_at_line(
  int status,
  int errnum,
  const char *filename,
  unsigned int line,
  const char *format,
  ...)
{
__ESBMC_HIDE:;
  if (status != 0)
    exit(status);
}
#endif
