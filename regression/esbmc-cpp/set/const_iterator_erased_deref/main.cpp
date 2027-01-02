#include <set>
#include <cassert>

int main()
{
  std::set<int> s;
  s.insert(1);
  s.insert(2);
  std::set<int>::const_iterator it = s.find(2);
  int v = *it;
  assert(v == 2);
  s.erase(1);
  assert(*s.cbegin() == 2);
  return 0;
}
