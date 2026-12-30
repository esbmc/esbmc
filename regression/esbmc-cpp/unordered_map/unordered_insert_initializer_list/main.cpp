#include <cassert>
#include <unordered_map>
#include <unordered_set>

int main()
{
  std::unordered_set<int> s = {1, 2};
  s.insert({2, 3});
  assert(s.size() == 3);
  assert(s.count(2) == 1 && s.count(3) == 1);

  std::unordered_map<int, int> m = {{1, 10}, {2, 20}};
  m.insert({{2, 21}, {3, 30}});
  assert(m.size() == 3);
  assert(m.count(2) == 1);
  assert(m.find(3)->second == 30);
}
