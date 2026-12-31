#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_multimap<int, int> c;
  c.reserve(2);
  c.insert({1, 1});
  c.insert({2, 2});
  auto it = c.find(1);
  c.erase(2);
  c.insert({3, 3}); // leaves an iterator to another element valid
  assert(it->first == 1);
  it = c.find(3);
  assert(it->first == 3);
  std::unordered_multimap<int, int>::const_iterator ci = it;
  assert(ci->first == 3);

  auto i = c.find(1);
  c.erase(3);
  c.insert({4, 4});
  int n = 0;
  for (; i != c.end(); ++i) // may step onto the reused slot
    n += i->first > 0;
  assert(n >= 1);
  std::unordered_multimap<int, int>::const_iterator first = c.find(1);
  c.erase(4);
  c.insert({5, 5});
  for (; first != c.end(); ++first)
    assert(first->first > 0);
}
