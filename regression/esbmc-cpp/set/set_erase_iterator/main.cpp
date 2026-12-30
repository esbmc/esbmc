#include <cassert>
#include <list>
#include <set>

int main()
{
  std::set<int> s;
  for (int i = 1; i <= 4; i++)
    s.insert(i);
  for (std::set<int>::iterator it = s.begin(); it != s.end();)
    if (*it % 2 == 0)
      it = s.erase(it);
    else
      ++it;
  assert(s.size() == 2 && s.count(1) == 1 && s.count(3) == 1);
  assert(s.erase(s.begin(), s.end()) == s.end());

  std::list<int> l;
  s.insert(l.begin(), l.end());
  assert(s.empty());
  l.push_back(2);
  l.push_back(2);
  std::multiset<int> m(l.begin(), l.end());
  assert(*m.erase(m.cbegin()) == 2 && m.size() == 1);
}
