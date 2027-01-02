#include <set>
#include <cassert>

int main()
{
  std::set<int> s;
  s.insert(1);
  s.insert(2);
  const std::set<int> &cs = s;
  std::set<int>::const_reverse_iterator it = cs.rbegin();
  s.erase(s.find(2));
  int v = *it;
  assert(v == 2);
  return 0;
}
