#include <cassert>

struct A
{
  int v, w;
};
struct B : A
{
  B(int x) : A(x, 2)
  {
  }
};

int main()
{
  B b(5);
  assert(b.v == 5 && b.w == 2);
}
