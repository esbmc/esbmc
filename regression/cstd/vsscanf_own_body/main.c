#include <assert.h>
#include <stdarg.h>

int vsscanf(const char *text, const char *format, va_list ap)
{
  return 3;
}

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
  int x = 7;
  assert(scan("5", "%d", &x) == 3);
  assert(x == 7);
  return 0;
}
