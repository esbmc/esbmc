#include <cassert>
#include <set>

int main()
{
  std::set<int> s;
  s.insert(1);
  s.insert(2);
  assert(*s.erase(s.begin()) == 1);
}
