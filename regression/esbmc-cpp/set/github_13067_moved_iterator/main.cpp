#include <cassert>
#include <set>
int main()
{
  std::set<int> s{1, 2, 3};
  auto it = s.begin();
  s.erase(2);
  ++it; // steps onto the position that held 2
  assert(*it == 3);

  std::set<int> a{1}, b{2, 3};
  it = a.begin();
  a.swap(b); // it stays valid and refers into b
  a.erase(2);
  *it;

  std::multiset<int> m{1, 2, 3, 4};
  auto pos = m.find(2);
  auto prev = pos;
  --prev;
  m.erase(pos);
  ++prev;
  assert(*prev == 3);
  return 0;
}
