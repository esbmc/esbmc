#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> c;
  c[1] = 1;
  c[2] = 2;
  c[3] = 3;
  auto it = c.find(1);
  auto last = c.find(3);
  c.erase(2);
  c[4] = 4;
  c.erase(it);
  c.erase(last);
  assert(c.size() == 1 && c.count(4) == 1);
  c.erase(c.end(), c.end());
  c.rehash(64);
  assert(c.erase(c.begin(), c.end()) == c.end());
  assert(c.empty());
}
