#include <algorithm>
#include <cassert>

bool is_large(int x)
{
  return x > 2;
}

int main()
{
  int a[4] = {1, 4, 2, 3}, b[4] = {4, 3, 2, 1}, c[4], d[4];
  assert(std::is_sorted_until(a, a + 4) == a + 2);
  assert(std::is_permutation(a, a + 4, b));
  assert(!std::is_permutation(a, a + 4, b, b + 3));

  std::pair<int *, int *> ends = std::partition_copy(a, a + 4, c, d, is_large);
  assert(ends.first == c + 2 && c[1] == 3);
  assert(ends.second == d + 2 && d[1] == 2);

  assert(std::copy_n(a, 2, c) == c + 2 && c[1] == 4);
  assert(std::move(b, b + 4, d) == d + 4 && d[3] == 1);

  int sum = 0;
  std::for_each_n(a, 2, [&](int x) { sum += x; });
  assert(sum == 5);
}
