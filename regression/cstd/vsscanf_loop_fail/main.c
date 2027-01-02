#include <assert.h>
#include <stdarg.h>
#include <stdio.h>

static int scan(const char *text, const char *format, ...)
{
  va_list ap;
  va_start(ap, format);
  int r = vsscanf(text, format, ap);
  va_end(ap);
  return r;
}

int main(void)
{
  int x = 0;
  while (1)
  {
    assert(x < 1000);
    scan("5", "%d", &x);
  }
}
