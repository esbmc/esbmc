#include <set>
#include <cassert>

int main()
{
  std::multiset<int> s;
  s.insert(1);
  s.insert(2);
  std::multiset<int>::iterator it = s.find(2);
  s.erase(it);
  int v = *it;
  assert(v == 2);
  return 0;
}
