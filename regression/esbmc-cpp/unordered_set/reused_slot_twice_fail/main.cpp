#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.insert(1);
  auto it = c.begin();
  c.erase(1);
  c.insert(2);
  c.erase(2);
  c.insert(1); // equal to the erased element, but not that element
  assert(*it == 1);
}
