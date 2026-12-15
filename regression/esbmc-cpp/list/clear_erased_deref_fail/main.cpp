#include <list>

int main()
{
  std::list<int> l;
  l.push_back(1); l.push_back(2);
  std::list<int>::iterator it = l.begin();
  l.clear();
  int v = *it;
  return v;
}
