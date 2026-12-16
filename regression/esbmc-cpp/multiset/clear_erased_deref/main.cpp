#include <set>

int main()
{
  std::multiset<int> c;
  c.insert(1); c.insert(2);
  c.clear();
  c.insert(3);
  int v = *c.begin();
  return v;
}
