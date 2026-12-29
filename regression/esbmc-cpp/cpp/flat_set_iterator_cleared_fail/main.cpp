#include <flat_set>

int main()
{
  std::flat_set<int> s;
  s.insert(1);
  auto it = s.begin();
  s.clear();
  int x = *it;
  (void)x;
}
