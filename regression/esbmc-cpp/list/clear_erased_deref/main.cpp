#include <list>

int main()
{
  std::list<int> l;
  l.push_back(1); l.push_back(2);
  l.clear();
  l.push_back(1); l.push_back(2);
  std::list<int>::iterator it = l.begin();
  int v = *it;
  __ESBMC_assert(v == 2 - 1, "head after clear and refill");
  return 0;
}
