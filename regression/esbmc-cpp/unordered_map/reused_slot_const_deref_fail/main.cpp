#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> c;
  c.insert({1, 1});
  std::unordered_map<int, int>::const_iterator it = c.begin();
  c.erase(1);
  c[2] = 2;
  assert(it->first == 2);
}
