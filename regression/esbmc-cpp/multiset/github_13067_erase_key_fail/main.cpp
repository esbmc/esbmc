#include <set>
int main()
{
  std::multiset<int> s;
  s.insert(1);
  s.insert(1);
  s.insert(2);
  s.insert(3);
  std::multiset<int>::iterator it = s.begin();
  ++it;
  s.erase(1);
  return *it;
}
