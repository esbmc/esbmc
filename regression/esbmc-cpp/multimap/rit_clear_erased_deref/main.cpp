#include <map>

int main()
{
  std::multimap<int,int> c;
  c.insert(std::make_pair(1, 1)); c.insert(std::make_pair(2, 2));
  c.clear();
  c.insert(std::make_pair(3, 3));
  std::multimap<int,int>::reverse_iterator it = c.rbegin();
  int v = it->second;
  return v;
}
