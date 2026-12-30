#include <cassert>
#include <valarray>

int main()
{
  std::valarray<int> a(3, 2);
  std::valarray<int> b = a * 2;
  a = b;
  assert(a[1] == 6);
}
