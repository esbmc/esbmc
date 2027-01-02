#include <assert.h>
#include <stdarg.h>

/* C23 7.16.1.4: only the va_list is needed, and a function may take nothing
 * but variable arguments. */
static int named(int n, ...)
{
  va_list ap;
  va_start(ap, n);
  int s = 0;
  for (int i = 0; i < n; i++)
    s += va_arg(ap, int);
  va_end(ap);
  return s;
}

static int short_form(int n, ...)
{
  va_list ap;
  va_start(ap);
  int s = n + va_arg(ap, int);
  va_end(ap);
  return s;
}

static int unnamed(...)
{
  va_list ap;
  va_start(ap);
  int a = va_arg(ap, int), b = va_arg(ap, int);
  va_end(ap);
  return a - b;
}

int main(void)
{
  assert(named(2, 3, 4) == 7);
  assert(short_form(1, 2) == 3);
  assert(unnamed(5, 2) == 3);
  return 0;
}
