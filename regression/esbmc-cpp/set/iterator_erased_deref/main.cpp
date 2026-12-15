#include <set>
#include <cassert>

int main()
{
  std::set<int> s;
  s.insert(1);
  s.insert(2);
  std::set<int>::iterator it = s.find(1);
  s.erase(2);
  assert(*it == 1);
  std::set<int>::iterator last = s.end();
  --last;
  assert(*last == 1);
  return 0;
}
