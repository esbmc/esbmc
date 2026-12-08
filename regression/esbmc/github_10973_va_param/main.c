// ap is a parameter of g, so it carries f's arguments, not g's own `bad`.
#include <stdarg.h>
#include <stdio.h>

static void g(const char *s, va_list ap, ...)
{
  vprintf(s, ap);
}

static void f(const char *s, ...)
{
  va_list p;
  char bad[1] = {'x'};
  va_start(p, s);
  g(s, p, bad);
  va_end(p);
}

int main(void)
{
  f("%s", "ok");
  return 0;
}
