#include <map>
#include <cassert>

int main()
{
  std::multimap<int, int> m;
  m.insert(std::make_pair(1, 10));
  m.insert(std::make_pair(2, 20));
  std::multimap<int, int>::iterator it = m.find(2);
  m.erase(it);
  int v = it->second;
  assert(v == 20);
  return 0;
}
