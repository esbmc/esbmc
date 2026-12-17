#include <list>

int main()
{
  std::list<int> l;
  l.push_back(1);
  l.push_back(2);
  l.push_back(3);
  std::list<int>::reverse_iterator it = l.rbegin();
  l.pop_back();
  int v = *it;
  return v;
}
