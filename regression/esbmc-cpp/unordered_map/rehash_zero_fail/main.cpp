#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> m;
  m.reserve(10);
  m.rehash(0); // may lower the number of buckets
  m.insert({1, 2});
  auto it = m.begin();
  m.insert({2, 3});
  assert(it->second == 2);
}
