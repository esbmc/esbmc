#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.insert(1);
  c.insert(2);
  c.insert(3);
  std::unordered_set<int> d = c;
  c.erase(d.begin(), c.end());
}
