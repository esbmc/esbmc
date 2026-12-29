#include <set>
#include <cassert>

int main()
{
  std::set<int> s;
  s.insert(1);
  s.insert(2);
  s.erase(1);
  std::set<int>::reverse_iterator it = s.rbegin();
  assert(*it == 2);
  return 0;
}
