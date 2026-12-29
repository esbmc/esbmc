#include <unordered_set>
int main() {
  std::unordered_multiset<int> s;
  s.insert(1);
  auto it = s.find(1);
  s.erase(1);          // invalidates it
  return *it;          // use after invalidation
}
