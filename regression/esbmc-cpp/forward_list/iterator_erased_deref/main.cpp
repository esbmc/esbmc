#include <forward_list>
#include <cassert>

int main()
{
  std::forward_list<int> l;
  l.push_front(3);
  l.push_front(2);
  l.push_front(1);
  std::forward_list<int>::iterator it = l.begin();
  it = l.erase_after(it);
  assert(*it == 3);
  assert(*l.begin() == 1);
  return 0;
}
