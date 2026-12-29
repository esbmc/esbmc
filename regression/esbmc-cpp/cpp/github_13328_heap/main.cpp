#include <cassert>
#include <cstdlib>

bool nondet_bool();

struct A
{
  int h;
};

struct B
{
  int g;
  A t;
};

int main()
{
  B w{1, {0}};
  B *m = (B *)malloc(2 * sizeof(B));
  if (!m)
    return 0;
  m[1].t.h = 0;
  B *p = nondet_bool() ? &w : &m[1];
  int &r = (p->*(&B::t)).h;
  r = 5;
  assert(w.t.h + m[1].t.h == 5);
  free(m);
}
