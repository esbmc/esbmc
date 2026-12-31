#include <flat_set>

int main()
{
  std::flat_set<int> s;
  s.insert(1);
  int x = *s.end();
  (void)x;
}
