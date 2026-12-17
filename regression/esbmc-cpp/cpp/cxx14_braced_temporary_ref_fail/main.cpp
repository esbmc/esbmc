// Before C++17 the element copy in `const W &r = W{M(8)};` is elided.
#include <cassert>

int live = 0;

struct M
{
  int v;
  M(int x) : v(x)
  {
    ++live;
  }
  M(const M &o) : v(o.v)
  {
    ++live;
  }
  ~M()
  {
    --live;
  }
};

struct W
{
  M m;
};

struct A
{
  M a[2];
};

W make()
{
  return W{M(4)};
}

int main()
{
  {
    const W &r = W{M(8)};
    assert(live == 2);
    assert(r.m.v == 8);
  }
  assert(live == 0);
  {
    const W &r = make();
    assert(live == 1);
  }
  assert(live == 0);
  {
    const A &r = A{{M(1), M(2)}};
    assert(live == 2);
  }
  assert(live == 0);
  return 0;
}
