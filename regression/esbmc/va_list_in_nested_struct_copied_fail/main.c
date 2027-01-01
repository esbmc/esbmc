#include <stdarg.h>

int vsnprintf(char *, __SIZE_TYPE__, const char *, va_list);

struct inner
{
  va_list v;
  int n;
};
struct outer
{
  int id;
  struct inner in;
};

// b.in.v denotes the arguments of f, not those of g.
static int g(va_list list, const char *s, ...)
{
  struct outer a, b;
  a.id = 1;
  a.in.n = 0;
  a.in.v = list;
  b = a;
  return vsnprintf(0, 0, s, b.in.v) + b.in.n;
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
