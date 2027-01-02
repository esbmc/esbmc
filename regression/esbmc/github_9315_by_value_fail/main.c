/* #9315: an i386 va_list is a pointer passed by value, so a callee's va_arg
 * does not move the caller's; the caller's next va_arg may read 5. */
#include <assert.h>
#include <stdarg.h>

static int first(va_list ap)
{
  return va_arg(ap, int);
}

static int g(int n, ...)
{
  va_list ap;
  va_start(ap, n);
  first(ap);
  int b = va_arg(ap, int);
  va_end(ap);
  return b;
}

int main()
{
  assert(g(0, 5, 6) == 6);
  return 0;
}
