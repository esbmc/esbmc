#include <stdarg.h>

int vsnprintf(char *, __SIZE_TYPE__, const char *, va_list);

static va_list same(va_list l)
{
  return l;
}

// q denotes the arguments of f, not those of g.
static int g(va_list outer, const char *s, ...)
{
  va_list q;
  q = same(outer);
  return vsnprintf(0, 0, s, q);
}

static int f(const char *s, ...)
{
  va_list p;
  va_start(p, s);
  int r = g(p, s, "x");
  va_end(p);
  return r;
}

int main(void)
{
  int r = f("%s", "longer than four");
  __ESBMC_assert(r < 5, "short");
  return 0;
}
