#include <unordered_set>

int main()
{
  std::unordered_multiset<int> c;
  c.insert(1);
  c.insert(2);
  auto it = c.begin();
  c.clear();
  return *it;
}
