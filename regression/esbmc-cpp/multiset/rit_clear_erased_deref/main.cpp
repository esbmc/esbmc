#include <set>

int main()
{
  std::multiset<int> c;
  c.insert(1); c.insert(2);
  c.clear();
  c.insert(3);
  std::multiset<int>::reverse_iterator it = c.rbegin();
  int v = *it;
  return v;
}
