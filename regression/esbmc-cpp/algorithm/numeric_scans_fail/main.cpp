#include <cassert>
#include <numeric>

int main()
{
  int a[3] = {1, 2, 3}, out[3];
  std::exclusive_scan(a, a + 3, out, 0);
  assert(out[2] == 6);
}
