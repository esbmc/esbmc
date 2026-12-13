#include <unordered_set>
#include <cassert>
int main() {
  std::unordered_multiset<int> s;
  s.insert(1);
  s.insert(2);
  auto it = s.find(1);
  s.erase(2);          // does not invalidate it
  assert(*it == 1);
  return 0;
}
