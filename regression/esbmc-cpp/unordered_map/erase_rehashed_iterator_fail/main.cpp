#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> c;
  c[1] = 1;
  c[2] = 2;
  c[3] = 3;
  auto it = c.find(1);
  c.rehash(64);
  c.erase(it);
}
