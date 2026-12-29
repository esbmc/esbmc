#include <deque>
#include <cassert>

int main()
{
  std::deque<int> d;
  d.push_back(1);
  d.push_back(2);
  std::deque<int>::reverse_iterator rit = d.rbegin();
  assert(*rit == 2);
  d.pop_back();
  rit = d.rbegin();
  assert(*rit == 1);
  return 0;
}
