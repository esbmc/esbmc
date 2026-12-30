#include <cassert>
#include <valarray>

int main()
{
  std::valarray<int> a(6, 3);
  a.resize(2);
  assert(a.size() == 3);
}
