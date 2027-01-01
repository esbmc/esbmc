#include <stdarg.h>

int vsnprintf(char *, __SIZE_TYPE__, const char *, va_list);

static int f(const char *s, ...)
{
  struct
  {
    va_list v;
  } q;
  va_start(q.v, s);
  int r = vsnprintf(0, 0, s, q.v);
  va_end(q.v);
  return r;
}

int main(void)
{
  int r = f("%s", "four");
  __ESBMC_assert(r == 4, "length of the argument");
  return 0;
}
