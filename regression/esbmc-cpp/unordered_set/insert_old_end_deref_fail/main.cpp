#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.reserve(10);
  c.insert(1);
  auto it = c.end();
  c.insert(2);
  return *it;
}
