#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.reserve(10);
  c.insert(1);
  auto first = c.begin();
  auto last = c.end();
  c.insert(2);
  assert(c.erase(first, last) == c.end());
  assert(c.count(1) == 0);
}
