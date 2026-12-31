#include <unordered_map>
#include <cassert>

int main()
{
  std::unordered_map<int, int> m;
  m[1] = 10;
  m[2] = 20;
  m.rehash(64);
  m.reserve(8);
  assert(m.size() == 2);
  assert(m.at(2) == 20);
  return 0;
}
