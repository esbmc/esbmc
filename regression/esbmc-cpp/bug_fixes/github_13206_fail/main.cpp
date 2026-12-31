#include <cassert>
#include <tuple>

int main()
{
  int a = 1, b = 2;
  std::tuple<int &> x(a), y(b);
  x.swap(y);
  assert(a == 2);
  assert(b == 2);
  return 0;
}
