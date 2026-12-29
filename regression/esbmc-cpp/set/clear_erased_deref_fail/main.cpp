#include <set>

int main()
{
  std::set<int> c;
  c.insert(1); c.insert(2);
  std::set<int>::iterator it = c.begin();
  c.clear();
  int v = *it;
  return v;
}
