#include <map>

int main()
{
  std::multimap<int,int> c;
  c.insert(std::make_pair(1, 1)); c.insert(std::make_pair(2, 2));
  std::multimap<int,int>::const_iterator it = c.cbegin();
  c.clear();
  int v = it->second;
  return v;
}
