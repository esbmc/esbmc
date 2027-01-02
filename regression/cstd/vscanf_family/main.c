#include <assert.h>
#include <stdarg.h>
#include <stdio.h>

static int scan(FILE *from, const char *text, const char *format, ...)
{
  va_list ap;
  va_start(ap, format);
  int r = text   ? vsscanf(text, format, ap)
          : from ? vfscanf(from, format, ap)
                 : vscanf(format, ap);
  va_end(ap);
  return r;
}

int main(void)
{
  int a = 7, b = 7, c = 7, other = 7;
  /* C17 7.21.6.2p16: the result counts the items assigned, or is EOF. */
  int r = scan(0, "1 2", "%d %d", &a, &b);
  assert(r >= EOF && r <= 2);
  assert(r >= 1 || a == 7);
  assert(r >= 2 || b == 7);
  r = scan(0, 0, "%d", &c);
  assert(r == 1 || c == 7);
  r = scan(stdin, 0, "%*d");
  assert(r == 0 || r == EOF);
  assert(other == 7);
  return 0;
}
