#include <assert.h>

static const char xy[2] = {'x', 'y'};
struct A
{
  const char *p;
  const char *r;
};
struct __attribute__((packed)) C
{
  char c;
  const char *q;
};
static const struct A a = {xy, xy};

int main()
{
  /* c.q takes bytes 1..8 of a, which straddle a.p and a.r. */
  struct C c = *(const struct C *)&a;
  char v = *c.q;
  assert(v == 'x');
}
