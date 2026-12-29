#include <map>
#include <cassert>

int main()
{
  std::map<int, int> m;
  m[1] = 10;
  m[2] = 20;
  std::map<int, int>::reverse_iterator it = m.rbegin();
  m.erase(2);
  int v = it->second;
  assert(v == 20);
  return 0;
}
