#include <assert.h>
#include <stdarg.h>

static int last(int n, ...)
{
  va_list ap;
  va_start(ap, n);
  int a = va_arg(ap, int);
  a = va_arg(ap, int);
  va_end(ap);
  return a;
}

int main(void)
{
  assert(last(0, 1, 2) == 1);
  return 0;
}
