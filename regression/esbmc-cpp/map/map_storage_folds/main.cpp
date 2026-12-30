// Every key and value is constant, so symex decides each check.
#include <cassert>
#include <map>

int main()
{
  std::map<int, int> m;
  m[2] = 20;
  m[1] = 10;
  m[3] = 30;
  assert(m.size() == 3);
  assert(m[1] == 10);
  assert(m.count(4) == 0);
  return 0;
}
