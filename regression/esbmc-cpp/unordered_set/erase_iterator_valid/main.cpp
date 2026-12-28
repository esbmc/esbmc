#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.insert(1);
  c.insert(2);
  c.insert(3);
  auto it = c.find(1);
  auto last = c.find(3);
  c.erase(2);
  c.insert(4);
  c.erase(it);
  c.erase(last);
  assert(c.size() == 1 && c.count(4) == 1);
  c.erase(c.end(), c.end());
  c.rehash(64);
  assert(c.erase(c.begin(), c.end()) == c.end());
  assert(c.empty());
}
