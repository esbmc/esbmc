#include <cassert>
#include <unordered_map>
#include <utility>

int main()
{
  std::unordered_multimap<int, int> c, d;
  c.insert({1, 1});
  d.insert({2, 2});
  auto it = c.begin();
  c.erase(1);
  c = d;
  assert(it->first == 2);
}
