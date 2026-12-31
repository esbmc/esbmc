#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.insert(1);
  auto it = c.begin();
  c.clear();
  c.insert(2);
  assert(*it == 2);
}
