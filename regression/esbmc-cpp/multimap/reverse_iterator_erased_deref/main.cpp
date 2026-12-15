#include <map>
#include <cassert>

int main()
{
  std::multimap<int, int> m;
  m.insert(std::make_pair(1, 10));
  m.insert(std::make_pair(2, 20));
  m.erase(m.find(1));
  std::multimap<int, int>::reverse_iterator it = m.rbegin();
  assert(it->second == 20);
  assert((*it).first == 2);
  return 0;
}
