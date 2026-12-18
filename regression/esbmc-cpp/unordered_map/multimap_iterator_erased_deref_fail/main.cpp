#include <unordered_map>
int main() {
  std::unordered_multimap<int, int> m;
  m.insert({1, 10});
  auto it = m.find(1);
  m.erase(1);          // invalidates it
  return it->second;   // use after invalidation
}
