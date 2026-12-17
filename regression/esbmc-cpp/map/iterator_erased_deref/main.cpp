#include <map>
#include <cassert>

int main()
{
  std::map<int, int> m;
  m[1] = 10;
  m[2] = 20;
  std::map<int, int>::iterator it = m.find(1);
  m.erase(2);
  assert(it->second == 10);
  std::map<int, int>::iterator last = m.end();
  --last;
  assert((*last).first == 1);
  return 0;
}
