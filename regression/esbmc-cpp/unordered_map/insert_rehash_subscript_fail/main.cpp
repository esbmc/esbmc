#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> c;
  c[1] = 1;
  auto it = c.find(1);
  c[2] = 2; // inserts, so it may rehash
  assert(it->second == 1);
}
