#include <cassert>
#include <deque>
int main()
{
  std::deque<int> d;
  for (int i = 1; i <= 5; i++)
    d.push_back(i);
  std::deque<int>::iterator it = d.erase(d.begin() + 1); // {1, 3, 4, 5}
  assert(*it == 3);
  std::deque<int>::const_iterator front = d.begin();
  d.erase(d.begin() + 2, d.end()); // {1, 3}: the front stays valid
  assert(*front == 1 && *it == 3 && d.size() == 2);
  return 0;
}
