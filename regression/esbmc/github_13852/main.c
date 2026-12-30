#include <assert.h>
struct W
{
  unsigned long p, m;
};
struct I
{
  int tag;
  struct W two;
};
struct S
{
  unsigned long n;
  struct I i;
};
_Bool nondet_bool(void);

void step(struct W *w)
{
  if (nondet_bool())
    w->p += 1;
  else
    w->p += 2;
}

int main(void)
{
  struct S s = {1, {1, {0, 7}}};
  step(&s.i.two);
  if (s.i.tag == 0)
    while (1)
      s.n++;
  assert(s.i.two.p == 1 || s.i.two.p == 2);
  assert(s.i.two.m == 7);
}
