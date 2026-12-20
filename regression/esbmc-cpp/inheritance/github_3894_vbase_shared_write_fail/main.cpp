// esbmc/esbmc#3894: a write through B must be visible through C, so the claim
// that C still sees the initial value is false.
#include <cassert>

struct V
{
  int v = 1;
};
struct B : virtual V
{
  int b = 2;
};
struct C : virtual V
{
  int c = 3;
};
struct D : B, C
{
};

int main()
{
  D d;
  B *bp = &d;
  C *cp = &d;
  bp->v = 4;
  assert(cp->v == 1);
  return 0;
}
