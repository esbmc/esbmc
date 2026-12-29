#include <deque>

int main()
{
  std::deque<int> d;
  d.push_back(1);
  d.push_back(2);
  std::deque<int>::reverse_iterator rit = d.rbegin();
  d.pop_back();
  int v = *rit;
  return v;
}
