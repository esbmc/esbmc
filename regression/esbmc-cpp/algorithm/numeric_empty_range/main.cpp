#include <cassert>
#include <numeric>
#include <vector>

int main()
{
  std::vector<int> none;
  int out[1] = {9};
  assert(std::partial_sum(none.begin(), none.end(), out) == out);
  assert(std::adjacent_difference(none.begin(), none.end(), out) == out);
  assert(out[0] == 9);
}
