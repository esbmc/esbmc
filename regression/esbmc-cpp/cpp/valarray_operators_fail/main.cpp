#include <cassert>
#include <valarray>

int main()
{
  std::valarray<int> a(6, 2);
  a &= 3;
  assert(a[0] == 6);
}
