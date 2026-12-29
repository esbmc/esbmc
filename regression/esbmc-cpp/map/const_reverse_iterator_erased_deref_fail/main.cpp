#include <map>
#include <cassert>

int main()
{
  std::map<int, int> m;
  m[1] = 10;
  m[2] = 20;
  const std::map<int, int> &cm = m;
  std::map<int, int>::const_reverse_iterator it = cm.rbegin();
  m.erase(2);
  int v = (*it).second;
  assert(v == 20);
  return 0;
}
