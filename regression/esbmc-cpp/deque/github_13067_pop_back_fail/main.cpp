#include <deque>
int main()
{
  std::deque<int> d;
  d.push_back(1);
  d.push_back(2);
  std::deque<int>::iterator it = d.begin() + 1;
  d.pop_back();
  d.push_back(9);
  return *it;
}
