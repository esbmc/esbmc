#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.insert(1);
  auto it = c.begin();
  c.erase(it);
  c.insert(2);
  c.erase(it);
}
