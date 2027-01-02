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

struct point
{
  int x, y;
};

int main(void)
{
  struct point p = {1, 2};
  scan("5", "%d", &p.x);
  assert(p.y == 2);
  assert(p.x == 1);
  return 0;
}
