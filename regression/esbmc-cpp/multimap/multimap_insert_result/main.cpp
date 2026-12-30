#include <cassert>
#include <map>

typedef std::multimap<int, int> C;

int count(const C &m, int key)
{
  std::pair<C::const_iterator, C::const_iterator> r = m.equal_range(key);
  assert(r.first == m.lower_bound(key) && r.second == m.upper_bound(key));
  int n = 0;
  for (; r.first != r.second; ++r.first)
    n++;
  return n;
}

int main()
{
  C m;
  C::iterator it = m.insert(std::make_pair(2, 20));
  assert(it->first == 2 && it->second == 20);

  // after the elements with an equivalent key
  it = m.insert(std::make_pair(2, 21));
  assert(it->second == 21 && it != m.begin());

  it = m.insert(m.end(), std::make_pair(1, 10));
  assert(it == m.begin() && it->second == 10);
  assert((++it)->second == 20);

  assert(count(m, 1) == 1 && count(m, 2) == 2 && count(m, 3) == 0);
  assert(m.lower_bound(0) == m.begin() && m.upper_bound(2) == m.end());

  const C &c = m;
  assert(c.size() == 3 && c.find(2)->second == 20 && c.find(3) == c.end());
}
