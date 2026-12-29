#include <list>
#include <cassert>

int main()
{
  std::list<int> l;
  l.push_back(1);
  l.push_back(2);
  l.pop_back();
  std::list<int>::reverse_iterator it = l.rbegin();
  assert(*it == 1);
  return 0;
}
