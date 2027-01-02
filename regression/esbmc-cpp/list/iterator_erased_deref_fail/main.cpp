#include <list>

int main()
{
  std::list<int> l;
  l.push_back(1);
  l.push_back(2);
  l.push_back(3);
  std::list<int>::iterator it = l.begin();
  ++it;
  l.erase(it);
  int v = *it;
  return v;
}
