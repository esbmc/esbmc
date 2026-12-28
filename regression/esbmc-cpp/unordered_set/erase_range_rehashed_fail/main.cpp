#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.insert(1);
  c.insert(2);
  c.insert(3);
  auto last = c.end();
  c.rehash(64);
  c.erase(c.begin(), last);
}
