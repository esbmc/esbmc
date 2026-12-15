#include <unordered_map>

int main()
{
  std::unordered_multimap<int,int> c;
  c.emplace(1, 1);
  c.emplace(2, 2);
  auto it = c.begin();
  c.clear();
  return it->second;
}
