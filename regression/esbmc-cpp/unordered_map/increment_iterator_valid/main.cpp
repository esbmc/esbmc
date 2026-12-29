#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> c;
  c[1] = 1;
  c[2] = 2;
  c[3] = 3;
  auto it = c.begin();
  c.erase(2);
  c.erase(it++);
  assert(it == c.find(3));
  ++it;
  assert(it == c.end());
  c.rehash(64);
  int n = 0;
  for (auto i = c.cbegin(); i != c.cend(); i++)
    n++;
  assert(n == 1);
}
