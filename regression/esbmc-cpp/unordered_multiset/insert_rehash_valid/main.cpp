#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_multiset<int> c;
  c.reserve(2);
  c.insert(1);
  auto it = c.begin();
  c.insert(2);
  assert(*it == 1);
  c.erase(2);
  c.insert(3);
  assert(*it == 1);
  const int &r = *it;
  c.insert(4); // may rehash, which keeps references valid
  assert(r == 1);
  it = c.find(1);
  assert(*it == 1);

  std::unordered_multiset<int> d(2);
  d.insert(1);

  std::unordered_multiset<int> e;
  e.swap(d);
  it = e.begin();
  e.insert(2);
  assert(*it == 1);
}
