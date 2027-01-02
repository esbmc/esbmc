#include <set>
int main()
{
  std::set<int> s{1, 2, 3, 4};
  auto it = s.find(2);
  s.erase(s.begin(), s.find(3));
  return *it;
}
