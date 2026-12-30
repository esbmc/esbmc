#include <cassert>
#include <map>

int main()
{
  std::multimap<int, int> m;
  m.insert(std::make_pair(1, 10));
  std::multimap<int, int>::iterator it = m.insert(std::make_pair(2, 20));
  // it points to the new element
  assert(it == m.end());
}
