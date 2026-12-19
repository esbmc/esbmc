#include <deque>
#include <cassert>

int main()
{
  std::deque<int> d;
  d.push_back(2);
  d.push_front(1);
  const std::deque<int> &c = d;
  assert(d.front() == 1 && d.back() == 2);
  assert(c.front() == 1 && c.back() == 2);
  d.pop_front();
  assert(d.front() == 2 && d.back() == 2);
  return 0;
}
