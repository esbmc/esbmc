#include <map>
#include <cassert>

int main()
{
  std::multimap<int, int> m;
  m.insert(std::make_pair(1, 10));
  m.insert(std::make_pair(2, 20));
  std::multimap<int, int>::iterator it = m.find(2);
  assert(it->second == 20);
  m.erase(it);
  it = m.find(1);
  assert(it->second == 10);
  return 0;
}
