#include <unordered_map>

int main()
{
  std::unordered_map<int, int> c;
  c.insert({1, 1});
  auto it = c.find(1);
  c.rehash(64);
  std::unordered_map<int, int>::const_iterator cit = it;
  return cit->second;
}
