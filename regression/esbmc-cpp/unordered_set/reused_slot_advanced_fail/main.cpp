#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.reserve(2);
  c.insert(1);
  c.insert(2);
  c.erase(2);
  c.insert(3);
  auto it = c.begin();
  while (*it != 3)
    ++it;
  c.erase(3);
  c.insert(4);
  assert(*it == 4);
}
