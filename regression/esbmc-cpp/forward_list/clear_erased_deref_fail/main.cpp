#include <forward_list>

int main()
{
  std::forward_list<int> l;
  l.push_front(1); l.push_front(2);
  std::forward_list<int>::iterator it = l.begin();
  l.clear();
  int v = *it;
  return v;
}
