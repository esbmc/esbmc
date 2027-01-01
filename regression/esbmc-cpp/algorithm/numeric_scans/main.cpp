#include <cassert>
#include <cfloat>
#include <climits>
#include <numeric>

int times(int a, int b)
{
  return a * b;
}

int main()
{
  int a[3] = {1, 2, 3}, out[3];
  assert(std::reduce(a, a + 3) == 6);
  assert(std::transform_reduce(a, a + 3, a, 0) == 14);

  assert(std::inclusive_scan(a, a + 3, out) == out + 3);
  assert(out[0] == 1 && out[1] == 3 && out[2] == 6);
  std::exclusive_scan(a, a + 3, a, 2, times);
  assert(a[0] == 2 && a[1] == 2 && a[2] == 4);

  assert(std::midpoint(INT_MAX, INT_MAX - 2) == INT_MAX - 1);
  assert(std::midpoint(4, 1) == 3 && std::midpoint(1.0, 2.0) == 1.5);
  assert(std::midpoint(DBL_TRUE_MIN, DBL_TRUE_MIN) == DBL_TRUE_MIN);
  assert(std::midpoint(DBL_MAX, DBL_MAX) == DBL_MAX);
  assert(std::midpoint(a, a + 2) == a + 1);
}
