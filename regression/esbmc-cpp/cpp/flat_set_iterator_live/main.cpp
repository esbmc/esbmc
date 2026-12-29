#include <flat_set>
#include <cassert>

int main()
{
  std::flat_set<int> s;
  s.insert(3);
  s.insert(1);
  s.insert(2);

  int sum = 0;
  for (auto it = s.begin(); it != s.end(); ++it)
    sum += *it;
  assert(sum == 6);

  assert(*(s.end() - 1) == 3);
  assert(s.begin()[1] == 2);
  assert(s.end() - s.begin() == 3);
  assert(*s.lower_bound(2) == 2);
  assert(s.upper_bound(3) == s.end());
  assert(s.find(5) == s.end());
}
