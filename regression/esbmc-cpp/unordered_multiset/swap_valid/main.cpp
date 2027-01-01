#include <cassert>
#include <unordered_set>
#include <utility>

int main()
{
  std::unordered_multiset<int> c, d;
  c.reserve(4);
  c.insert(1);
  d.insert(3);
  d.erase(3);
  d.insert(2); // in the erased slot
  auto it = c.begin();
  auto other = d.begin();
  c.swap(d); // an iterator follows its element
  assert(*it == 1 && *other == 2);
  assert(it == d.begin() && other == c.begin());
  auto later = d.begin();
  std::swap(c, d);
  assert(*it == 1 && *other == 2);
  assert(later == it && it == c.begin() && other == d.begin());

  c.swap(d);
  d.erase(1);
  assert(d.empty());
  assert(*other == 2);
}
