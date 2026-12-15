#include <map>
#include <cassert>

int main()
{
  std::map<int, int> m;
  m[1] = 10;
  m[2] = 20;
  const std::map<int, int> &c = m;
  std::map<int, int>::const_iterator it = c.find(2);
  assert((*it).second == 20);
  assert(c.begin()->first == 1);
  return 0;
}
