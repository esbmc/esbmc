#include <map>
#include <cassert>

int main()
{
  std::map<int, int> m;
  m[1] = 10;
  m[2] = 20;
  m.erase(1);
  std::map<int, int>::reverse_iterator it = m.rbegin();
  assert(it->second == 20);
  assert((*it).first == 2);
  return 0;
}
