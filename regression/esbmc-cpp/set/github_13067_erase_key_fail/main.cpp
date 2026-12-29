#include <set>
int main()
{
  std::set<int> s{1, 2};
  auto it = s.find(1);
  s.erase(1);
  return *it;
}
