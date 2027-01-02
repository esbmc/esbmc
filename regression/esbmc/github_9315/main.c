/* #9315: a pointer-typed va_list (Darwin, i386-macos) passed to a callee
 * must read the caller's variadic arguments, not the callee's. */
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
  int b = va_arg(cp, int);
  va_end(cp);
  return a * 10 + b;
}

static int first(va_list ap)
{
  return va_arg(ap, int);
}

static int g(int n, ...)
{
  va_list ap;
  va_start(ap, n);
  int r = n == 1 ? mid(0, ap, 9) : n == 2 ? first(ap) : copy2(0, ap, 7, 8);
  va_end(ap);
  return r;
}

int main()
{
  assert(g(1, 3) == 3);
  assert(g(2, 4) == 4);
  assert(g(0, 5, 6) == 56);
  return 0;
}
