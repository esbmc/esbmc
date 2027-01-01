#include <cassert>
#include <unordered_map>
#include <utility>

int main()
{
  std::unordered_map<int, int> c, d;
  c.insert({1, 1});
  d.insert({2, 2});
  std::unordered_map<int, int>::const_iterator it = c.begin();
  c = std::move(d);
  assert(it->first == 2);
}
