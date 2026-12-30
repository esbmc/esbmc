#include <cassert>
#include <unordered_map>
#include <unordered_set>

int main()
{
  std::unordered_multiset<int> s = {1, 2};
  s.insert({2, 3});
  assert(s.size() == 4);
  assert(s.count(2) == 2 && s.count(3) == 1);

  std::unordered_multimap<int, int> m = {{1, 10}, {2, 20}};
  m.insert({{2, 21}, {3, 30}});
  assert(m.size() == 4);
  assert(m.count(2) == 2);
  assert(m.find(3)->second == 30);
}
