#include <cassert>
#include <set>
int main()
{
  std::set<int> s{1, 2, 3};
  auto it = s.find(1);
  s.erase(2);
  assert(*it == 1);
  s.erase(1);
  it = s.begin();
  assert(*it == 3);
  s.clear();
  s.insert(4);
  assert(*s.begin() == 4);
  return 0;
}
