#include <cassert>
#include <map>

typedef std::multimap<int, int> C;

int main()
{
  C m;
  m.insert(std::make_pair(1, 10));
  m.insert(std::make_pair(2, 20));
  m.insert(std::make_pair(3, 30));

  C::iterator it = m.erase(m.begin());
  assert(it == m.begin() && it->first == 2 && it->second == 20);

  C::const_iterator last = --m.end();
  it = m.erase(last);
  assert(it == m.end() && m.size() == 1);

  assert(m.erase(m.begin(), m.begin()) == m.begin());
  assert(m.erase(m.begin(), m.end()) == m.end());
  assert(m.empty());
}
