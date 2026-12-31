#include <set>
#include <cassert>

int main()
{
  std::multiset<int> s;
  s.insert(1);
  s.insert(2);
  const std::multiset<int> &c = s;
  std::multiset<int>::const_reverse_iterator it = c.rbegin();
  s.erase(s.find(2));
  int v = *it;
  assert(v == 2);
  return 0;
}
