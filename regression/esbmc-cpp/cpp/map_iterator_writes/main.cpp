#include <cassert>
#include <map>
#include <utility>

int main()
{
  std::map<int, int> m;
  m[1] = 2;
  m[3] = 4;
  std::map<int, int>::iterator i = m.begin();
  std::map<int, int>::iterator old = i++;
  old->second = 5;
  (*i).second = 6;
  assert(old->first == 1 && m[1] == 5 && m[3] == 6);

  std::multimap<int, int> mm;
  mm.insert(std::make_pair(1, 2));
  mm.begin()->second = 7;
  assert(mm.rbegin()->second == 7);
  return 0;
}
