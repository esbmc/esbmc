#include <cassert>
#include <map>
#include <unordered_set>

// <map> assigns to raw storage, so the members of c start out arbitrary.
int main()
{
  std::map<int, std::unordered_set<int>> m;
  std::unordered_set<int> &c = m[1];
  c.insert(1);
  auto it = c.begin();
  assert(*it == 1);

  std::unordered_set<int> d;
  d.insert(2);
  auto other = d.begin();
  c.swap(d);
  assert(*it == 1 && *other == 2);
}
