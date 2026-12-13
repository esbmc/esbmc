#include <set>
#include <cassert>

int main()
{
  std::set<int> s;
  s.insert(1);
  s.insert(2);
  std::set<int>::iterator it = s.find(2);
  s.erase(it);
  int v = *it;
  assert(v == 2);
  return 0;
}
