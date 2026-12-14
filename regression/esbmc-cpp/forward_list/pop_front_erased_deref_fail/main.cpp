#include <forward_list>

int main()
{
  std::forward_list<int> l;
  l.push_front(2);
  l.push_front(1);
  std::forward_list<int>::iterator it = l.begin();
  l.pop_front();
  int v = *it;
  return v;
}
