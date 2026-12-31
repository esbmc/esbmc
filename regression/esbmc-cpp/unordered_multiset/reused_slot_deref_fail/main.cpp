#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_multiset<int> c;
  c.insert(1);
  auto it = c.begin();
  c.erase(1);
  c.insert(2);
  assert(*it == 2);
}
