#include <set>

int main()
{
  std::multiset<int> c;
  c.insert(1); c.insert(2);
  c.clear();
  c.insert(3);
  std::multiset<int>::const_iterator it = c.cbegin();
  int v = *it;
  return v;
}
