#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c, d, e;
  c.insert(1);
  d.insert(2);
  e.insert(3);
  auto it = c.begin();
  c.swap(d);
  c = e; // leaves the element it points to, now in d
  assert(*it == 1);
  assert(it == d.begin());
}
