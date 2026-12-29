// A program may use these names for its own macros before it includes a header.
#define N 4
#define M 3

#include <algorithm>
#include <array>
#include <bitset>
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <numeric>
#include <vector>
#include <cassert>

int main()
{
  int a[N] = {4, 1, 3, 2};
  std::sort(std::begin(a), std::end(a));
  std::array<int, M> b = {{1, 2, 3}};
  std::vector<int> v(N, M);
  std::bitset<N> s(M);
  assert(a[0] == 1 && b.size() == M && v.size() == N && s.count() == 2);
}
