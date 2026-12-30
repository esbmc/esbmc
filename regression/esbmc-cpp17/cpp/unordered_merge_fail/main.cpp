#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> s{1, 2}, t{2, 3};
  s.merge(t);
  assert(t.empty());
}
