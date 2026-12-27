#include <cassert>
#include <set>
int main()
{
  std::multiset<int> s;
  s.insert(1);
  s.insert(2);
  s.insert(2);
  s.insert(3);
  std::multiset<int>::iterator it = s.begin();
  s.erase(2);
  assert(*it == 1 && s.size() == 2);
  return 0;
}
