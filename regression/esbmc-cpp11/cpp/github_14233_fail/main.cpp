#include <cassert>

struct A
{
  int v;
};
struct B : A
{
  B(int x) : A{x}
  {
  }
};
static B b(5);

int main()
{
  assert(b.v == 0);
}
