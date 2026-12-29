#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_multiset<int> c;
  c.insert(1);
  auto it = c.begin();
  c.insert(2); // may rehash
  assert(*it == 1);
}
