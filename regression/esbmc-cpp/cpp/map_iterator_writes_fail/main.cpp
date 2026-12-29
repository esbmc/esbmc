#include <cassert>
#include <map>

int main()
{
  std::map<int, int> m;
  m[1] = 2;
  m.find(1)->second = 7;
  assert(m[1] == 2);
  return 0;
}
