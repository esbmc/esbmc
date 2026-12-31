#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_multimap<int, int> c;
  c.insert({1, 1});
  auto it = c.begin();
  c.erase(1);
  c.insert({2, 2});
  assert(it->first == 2);
}
