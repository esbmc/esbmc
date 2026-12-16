#include <set>

int main()
{
  std::multiset<int> c;
  c.insert(1); c.insert(2);
  std::multiset<int>::reverse_iterator it = c.rbegin();
  c.clear();
  int v = *it;
  return v;
}
