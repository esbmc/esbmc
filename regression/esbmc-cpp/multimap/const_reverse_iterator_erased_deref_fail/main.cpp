#include <map>
#include <cassert>

int main()
{
  std::multimap<int, int> m;
  m.insert(std::make_pair(1, 10));
  m.insert(std::make_pair(2, 20));
  const std::multimap<int, int> &cm = m;
  std::multimap<int, int>::const_reverse_iterator it = cm.rbegin();
  m.erase(m.find(2));
  int v = (*it).second;
  assert(v == 20);
  return 0;
}
