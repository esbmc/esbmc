#include <cassert>
#include <valarray>

int main()
{
  std::valarray<int> a(1, 3);
  a[std::slice(0, 2, 2)] = 9;
  assert(a[0] == 1);
}
