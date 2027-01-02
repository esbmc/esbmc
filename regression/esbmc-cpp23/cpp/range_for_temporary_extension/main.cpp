// #8090: C++23 extends every temporary of a range-for's initializer to the
// end of the loop (P2718R0, [class.temporary]), so the W temporary that
// get() is called on stays alive while the loop reads its array. Before
// C++23 the read dangles; see esbmc-cpp/cpp/dangling_temporary_ref.
#include <cassert>

struct V
{
  int a[2];
};

struct W
{
  V v;
  const V &get() const
  {
    return v;
  }
};

int main()
{
  int s = 0;
  for (int x : W{{{1, 2}}}.get().a)
    s += x;
  assert(s == 3);
  return 0;
}
