#include <cassert>
#include <valarray>

int main()
{
  int *first;
  {
    std::valarray<int> a(3, 2);
    first = &a[0];
  }
  assert(*first == 3);
}
