#include <set>
#include <cassert>

int main()
{
  std::multiset<int> s;
  s.insert(1);
  s.insert(2);
  s.insert(2);
  std::multiset<int>::iterator it = s.find(1);
  s.erase(2);
  assert(*it == 1);
  std::multiset<int>::const_iterator cit = s.cbegin();
  assert(*cit == 1);
  std::multiset<int>::iterator last = s.end();
  --last;
  assert(*last == 1);
  return 0;
}
