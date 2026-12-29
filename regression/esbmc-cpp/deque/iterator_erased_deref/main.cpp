#include <deque>
#include <cassert>

int main()
{
  std::deque<int> d;
  d.push_back(1);
  d.push_back(2);
  d.push_back(3);
  std::deque<int>::iterator it = d.begin();
  ++it;
  it = d.erase(it);
  assert(*it == 3);
  assert(d.size() == 2);
  return 0;
}
