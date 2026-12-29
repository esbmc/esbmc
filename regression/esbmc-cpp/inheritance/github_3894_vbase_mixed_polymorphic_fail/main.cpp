// esbmc/esbmc#3894: (fails) a polymorphic virtual base anywhere in the program
// keeps every class on one layout, so a data-only virtual base in another
// branch of the hierarchy still resolves.
#include <cassert>

struct V
{
  int v = 1;
};
struct W
{
  int w = 2;
  virtual ~W()
  {
  }
};
struct B : virtual V
{
  int b = 3;
};
struct C : virtual W
{
  int c = 4;
};
struct D : B, C
{
};

int main()
{
  D d;
  assert(d.v == 1 && d.w == 2 && d.b == 3 && d.c == 4);
  B *bp = &d;
  bp->v = 7;
  assert(d.v == 7);
  C *cp = &d;
  assert(cp->w == 3);
  return 0;
}
