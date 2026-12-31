#include <cassert>
#include <valarray>

int main()
{
  int init[] = {1, 2, 3, 4};
  std::valarray<int> a(init, 4);
  a[a == 2] = 0;
  assert(a[0] == 1 && a[1] == 0);

  a[std::slice(0, 2, 2)] += std::valarray<int>(10, 2);
  assert(a[0] == 11 && a[2] == 13 && a[3] == 4);

  std::size_t positions[] = {3, 0};
  std::valarray<int> b = a[std::valarray<std::size_t>(positions, 2)];
  assert(b[0] == 4 && b[1] == 11);

  std::valarray<std::size_t> lengths(2, 2), strides(1, 2);
  strides[0] = 2;
  a[std::gslice(0, lengths, strides)] = 5;
  assert(a[0] == 5 && a[3] == 5);
}
