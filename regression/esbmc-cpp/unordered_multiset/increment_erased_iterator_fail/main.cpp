#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_multiset<int> c;
  c.insert(1);
  c.insert(1);
  auto it = c.find(1);
  c.erase(1);
  ++it;
}
