#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_multimap<int, int> c;
  c.insert({1, 1});
  c.insert({1, 2});
  auto it = c.find(1);
  c.erase(1);
  ++it;
}
