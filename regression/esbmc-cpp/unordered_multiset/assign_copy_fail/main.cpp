#include <cassert>
#include <unordered_set>
#include <utility>

int main()
{
  std::unordered_multiset<int> c, d;
  c.insert(1);
  d.insert(2);
  auto it = c.begin();
  c.erase(1);
  c = d;
  assert(*it == 2);
}
