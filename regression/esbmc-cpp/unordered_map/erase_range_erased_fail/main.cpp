#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> c;
  c[1] = 1;
  c[2] = 2;
  c[3] = 3;
  auto it = c.find(2);
  c.erase(2);
  c.erase(it, c.end());
}
