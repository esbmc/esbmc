#include <cassert>
int dtors = 0;
struct C
{
  int v;
  C(int x) : v(x) {}
  C(const C &o) : v(o.v) {}
  ~C() { ++dtors; }
};
struct S
{
  C c;
};
int main()
{
  {
    C arr[2] = {C(1), C(2)};
    S s = {C(3)};
  }
  assert(dtors == 3);
  return 0;
}
