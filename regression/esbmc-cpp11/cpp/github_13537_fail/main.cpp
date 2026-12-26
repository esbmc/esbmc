// Needs a lambda body that cannot be converted: here, a copy of a 2-D array member.
#include <cassert>
int main()
{
  [](int v) {
    struct A
    {
      int a[2][2];
    };
    A a{};
    A b = a;
    (void)b;
    assert(v == 0);
  }(1);
}
