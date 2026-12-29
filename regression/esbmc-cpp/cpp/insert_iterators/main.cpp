#include <algorithm>
#include <cassert>
#include <iterator>
#include <list>
#include <set>
#include <vector>

int nondet_int();

int main()
{
  int x = nondet_int();
  int a[2] = {x, 2};

  std::vector<int> v;
  std::copy(a, a + 2, std::back_inserter(v));
  assert(v.size() == 2 && v[0] == x && v[1] == 2);

  std::list<int> l;
  std::copy(a, a + 2, std::front_inserter(l));
  assert(l.size() == 2 && l.front() == 2 && l.back() == x);

  std::copy(a, a + 2, std::inserter(v, v.begin() + 1));
  assert(v.size() == 4 && v[1] == x && v[2] == 2 && v[3] == 2);

  std::set<int> s;
  std::copy(a + 1, a + 2, std::inserter(s, s.end()));
  assert(s.count(2) == 1);
  return 0;
}
