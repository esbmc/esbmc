#include <list>
#include <cassert>

int main()
{
  std::list<int> l;
  l.push_back(1);
  l.push_back(2);
  l.push_back(3);
  std::list<int>::iterator it = l.begin();
  ++it;
  it = l.erase(it);
  assert(*it == 3);
  l.pop_front();
  assert(l.front() == 3 && l.size() == 1);
  return 0;
}
