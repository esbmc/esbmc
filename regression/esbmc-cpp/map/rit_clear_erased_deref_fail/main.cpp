#include <map>

int main()
{
  std::map<int,int> c;
  c.insert(std::make_pair(1, 1)); c.insert(std::make_pair(2, 2));
  std::map<int,int>::reverse_iterator it = c.rbegin();
  c.clear();
  int v = it->second;
  return v;
}
