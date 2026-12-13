#include <set>
#include <cassert>

int main()
{
  std::set<int> s;
  s.insert(1);
  s.insert(2);
  std::set<int>::reverse_iterator it = s.rbegin();
  s.erase(s.find(2));
  int v = *it;
  assert(v == 2);
  return 0;
}
