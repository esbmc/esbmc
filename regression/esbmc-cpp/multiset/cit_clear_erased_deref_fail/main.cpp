#include <set>

int main()
{
  std::multiset<int> c;
  c.insert(1); c.insert(2);
  std::multiset<int>::const_iterator it = c.cbegin();
  c.clear();
  int v = *it;
  return v;
}
