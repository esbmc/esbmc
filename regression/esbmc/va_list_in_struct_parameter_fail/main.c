#include <stdarg.h>

int vsnprintf(char *, __SIZE_TYPE__, const char *, va_list);

struct args
{
  va_list v;
};

// q.v denotes the arguments of f, not those of g.
static int g(struct args q, const char *s, ...)
{
  return vsnprintf(0, 0, s, q.v);
}

static int f(const char *s, ...)
{
  struct args p;
  va_start(p.v, s);
  int r = g(p, s, "x");
  va_end(p.v);
  return r;
}

int main(void)
{
  int r = f("%s", "longer than four");
  __ESBMC_assert(r < 5, "short");
  return 0;
}
