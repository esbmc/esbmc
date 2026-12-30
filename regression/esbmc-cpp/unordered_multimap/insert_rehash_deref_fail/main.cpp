#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_multimap<int, int> c;
  c.insert({1, 1});
  auto it = c.begin();
  c.insert({2, 2}); // may rehash
  assert(it->first == 1);
}
