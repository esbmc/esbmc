// When two sibling bases share a virtual base, the siblings' own non-virtual
// members must read correctly from the complete object (github #3894).
#include <cassert>

struct A
{
  int a = 1;
};
struct B : virtual A
{
  int b = 2;
};
struct C : virtual A
{
  int c = 3;
};
struct D : B, C
{
  int d = 4;
};

int main()
{
  D o;
  assert(o.a == 1);
  assert(o.b == 2);
  assert(o.c == 4);
  assert(o.d == 4);
  return 0;
}
