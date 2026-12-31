#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.insert(1);
  c.insert(2);
  c.insert(3);
  auto it = c.begin();
  c.erase(2);
  c.erase(it++);
  assert(it == c.find(3));
  ++it;
  assert(it == c.end());
  c.rehash(64);
  int n = 0;
  for (auto i = c.cbegin(); i != c.cend(); i++)
    n++;
  assert(n == 1);
}
