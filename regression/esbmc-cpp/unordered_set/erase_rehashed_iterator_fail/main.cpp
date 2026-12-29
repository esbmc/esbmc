#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.insert(1);
  c.insert(2);
  c.insert(3);
  auto it = c.find(1);
  c.rehash(64);
  c.erase(it);
}
