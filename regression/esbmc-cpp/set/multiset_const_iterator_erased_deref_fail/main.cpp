#include <set>
#include <cassert>

int main()
{
  std::multiset<int> s;
  s.insert(1);
  s.insert(2);
  std::multiset<int>::const_iterator it = s.find(2);
  s.erase(2);
  int v = *it;
  assert(v == 2);
  return 0;
}
