/* #9315: an i386 va_list is a char * whose target ESBMC does not model, so
 * reading through it must not be proved to give anything in particular. */
#include <assert.h>
#include <stdarg.h>

static int g(int n, ...)
{
  va_list ap;
  va_start(ap, n);
  int x = *(int *)ap;
  va_end(ap);
  return x;
}

int main()
{
  assert(g(0, 5) != 5);
  return 0;
}
