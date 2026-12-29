#include <deque>

int main()
{
  std::deque<int> d;
  d.push_back(1);
  d.pop_front();
  int x = d.back();
  (void)x;
  return 0;
}
