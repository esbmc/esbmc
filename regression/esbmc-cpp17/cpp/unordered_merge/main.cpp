#include <cassert>
#include <unordered_map>
#include <unordered_set>

int main()
{
  std::unordered_map<int, int> a{{1, 2}}, b{{1, 5}, {3, 4}};
  a.merge(b);
  // the element whose key was there already stays behind
  assert(a.size() == 2 && a[1] == 2 && a[3] == 4);
  assert(b.size() == 1 && b.at(1) == 5);

  auto range = a.equal_range(3);
  assert(range.first->second == 4);
  assert(a.equal_range(7).first == a.end());

  std::unordered_set<int> s{1, 2}, t{2, 3};
  s.merge(t);
  assert(s.size() == 3 && t.size() == 1);
  assert(*s.equal_range(3).first == 3);
}
