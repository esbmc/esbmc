#include <cassert>
#include <unordered_set>
#include <utility>

int main()
{
  std::unordered_multiset<int> c, d;
  c.insert(1);
  d.insert(1);
  auto it = c.begin();
  auto other = d.begin();
  c.swap(d); // keeps iterators valid
  assert(*it == 1 && *other == 1);
  std::swap(c, d);
  assert(*it == 1 && *other == 1);

  c = d;
  assert(*other == 1);
  it = c.begin();
  assert(*it == 1);
  assert(++it == c.end());
}
