#include <cassert>
#include <map>
#include <set>
int main()
{
  std::map<int, std::set<int>> m;
  m[1].insert(3);
  assert(*m[1].begin() == 3);
  return 0;
}
