#include <stdarg.h>
int f(int n, ...)
{
  va_list ap;
  va_start(ap, n);
  int x = va_arg(ap, int);
  va_end(ap);
  return 0;
}
int main(void)
{
  f(1, 2);
  return 0;
}
