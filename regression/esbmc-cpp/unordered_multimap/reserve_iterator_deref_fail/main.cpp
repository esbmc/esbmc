#include <unordered_map>
#include <cassert>

int main()
{
  std::unordered_multimap<int, int> c;
  c.insert({1, 1});
  auto it = c.find(1);
  c.reserve(8);
  return it->second;
}
