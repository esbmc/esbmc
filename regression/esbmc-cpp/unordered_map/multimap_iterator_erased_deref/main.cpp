#include <unordered_map>
#include <cassert>
int main() {
  std::unordered_multimap<int, int> m;
  m.insert({1, 10});
  m.insert({2, 20});
  auto it = m.find(1);
  m.erase(2);          // does not invalidate it
  assert(it->second == 10);
  return 0;
}
