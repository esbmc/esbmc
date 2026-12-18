// esbmc/esbmc#7025 residual: a virtual base shared by two sibling bases is
// stored once, and the upcast to R must still reach R's own members.
#include <cassert>

struct V
{
  int v;
};
struct L : virtual V
{
  int l;
};
struct R : virtual V
{
  int r;
};
struct D : L, R
{
};

int main()
{
  D d;
  R *pr = &d;
  pr->r = 7;
  assert(d.r == 7);
  return 0;
}
