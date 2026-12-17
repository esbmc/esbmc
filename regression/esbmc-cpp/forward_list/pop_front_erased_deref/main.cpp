#include <forward_list>
#include <cassert>

int main()
{
  std::forward_list<int> l;
  l.push_front(2);
  l.push_front(1);
  l.pop_front();
  std::forward_list<int>::iterator it = l.begin();
  assert(*it == 2);
  return 0;
}
