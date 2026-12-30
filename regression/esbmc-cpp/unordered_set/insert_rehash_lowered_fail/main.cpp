#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.reserve(10);
  c.rehash(1); // may lower the number of buckets
  c.insert(1);
  auto it = c.begin();
  c.insert(2);
  assert(*it == 1);
}
