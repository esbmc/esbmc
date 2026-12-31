#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_multiset<int> c;
  c.reserve(2);
  c.insert(1);
  c.insert(2);
  auto it = c.find(1);
  c.erase(2);
  c.insert(3); // leaves an iterator to another element valid
  assert(*it == 1);
  it = c.find(3);
  assert(*it == 3);

  auto i = c.find(1);
  c.erase(3);
  c.insert(4);
  int n = 0;
  for (; i != c.end(); ++i) // may step onto the reused slot
    n += *i > 0;
  assert(n >= 1);
}
