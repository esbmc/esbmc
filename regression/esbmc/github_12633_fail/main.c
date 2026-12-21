#include <assert.h>

static const char xy[2] = {'x', 'y'};
struct A
{
  const signed char *p;
  unsigned char n[8];
};
struct B
{
  const unsigned char *p;
  unsigned long n;
};
static const struct A a = {(const signed char *)xy, {2, 0, 0, 0, 0, 0, 0, 0}};

int main()
{
  struct B b = *(const struct B *)&a;
  assert(b.p[0] == 'y');
}
