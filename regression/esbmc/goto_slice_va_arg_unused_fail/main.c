// An unused va_arg still checks va_start and advances the cursor.
#include <stdarg.h>
int f(int n, ...)
{
  va_list ap;
  int x = va_arg(ap, int);
  return 0;
}
int main(void)
{
  f(1, 2);
  return 0;
}
