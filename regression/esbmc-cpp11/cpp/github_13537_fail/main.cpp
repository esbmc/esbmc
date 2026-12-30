// Needs a lambda body that cannot be converted: here, a constructor inherited
// from a virtual base.
#include <cassert>
int main()
{
  [](int v) {
    struct A
    {
      int a;
      A(int x) : a(x)
      {
      }
    };
    struct B : virtual A
    {
      using A::A;
    };
    B b(v);
    assert(v == 0);
  }(1);
}
