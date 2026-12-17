#include <forward_list>

int main()
{
  std::forward_list<int> l;
  l.push_front(1); l.push_front(2);
  l.clear();
  l.push_front(1); l.push_front(2);
  std::forward_list<int>::iterator it = l.begin();
  int v = *it;
  __ESBMC_assert(v == 2, "head after clear and refill");
  return 0;
}
