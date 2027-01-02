#include <assert.h>

static const char xy[2] = {'x', 'y'};
struct A
{
  unsigned long n;
  const signed char *p;
};
struct B
{
  unsigned long n;
  const unsigned char *p;
};
static const struct A a = {2, (const signed char *)xy};

int main()
{
  struct B b = *(const struct B *)&a;
  assert(b.p[1] == 'y');
}
