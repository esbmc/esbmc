#include <cassert>
#include <utility>

int main()
{
  int a = 1;
  const int &r = std::as_const(a);
  a = 4;
  assert(r == 1);
}
