/* #9315: a pointer-typed va_list (Darwin, i386-macos) passed to a callee
 * reads the caller's variadic arguments; 9 is the callee's own. */
#include <assert.h>
#include <stdarg.h>

static int mid(int n, va_list outer, ...)
{
  return va_arg(outer, int);
}

static int copy2(int n, va_list ap, ...)
{
  va_list cp;
  va_copy(cp, ap);
  int a = va_arg(cp, int);
  va_end(cp);
  return a;
}

static int g(int n, ...)
{
  va_list ap;
  va_start(ap, n);
  int r = n ? mid(0, ap, 9) : copy2(0, ap, 7);
  va_end(ap);
  return r;
}

int main()
{
  assert(g(1, 3) == 9 || g(0, 5) == 7);
  return 0;
}
