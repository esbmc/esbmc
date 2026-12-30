#include <cassert>
#include <numeric>

int main()
{
  int a[1] = {4}, out[1] = {9};
  std::partial_sum(a, a, out);
  assert(out[0] == 4);
}
