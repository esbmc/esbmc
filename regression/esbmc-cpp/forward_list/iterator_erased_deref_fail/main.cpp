#include <forward_list>

int main()
{
  std::forward_list<int> l;
  l.push_front(3);
  l.push_front(2);
  l.push_front(1);
  std::forward_list<int>::iterator it = l.begin();
  std::forward_list<int>::iterator victim = it;
  ++victim;
  l.erase_after(it);
  int v = *victim;
  return v;
}
