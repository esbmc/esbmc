#include <cassert>
#include <deque>
#include <utility>
#include <vector>

int nondet_int();

int main()
{
  int x = nondet_int();
  std::vector<std::pair<int, int>> v;
  v.emplace(v.begin(), 1, 2);
  auto i = v.emplace(v.cbegin(), x, 4);
  assert(i->first == x && v[1].second == 2);

  std::deque<int> d{1};
  d.emplace_back(2)++;
  d.emplace_front(x);
  d.emplace(d.begin() + 1, 7);
  d.shrink_to_fit();
  assert(d.size() == 4 && d[0] == x && d[1] == 7);
  assert(d[2] == 1 && d[3] == 2);
  return 0;
}
