#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> c;
  c.reserve(10);
  c.insert({1, 1});
  std::unordered_map<int, int>::const_iterator it = c.begin();
  ++it;
  c.insert({2, 2});
  return it->second;
}
