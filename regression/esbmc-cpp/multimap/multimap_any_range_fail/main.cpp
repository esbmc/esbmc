#include <cassert>
#include <map>

int main()
{
  std::multimap<int, int> a;
  a.insert(std::make_pair(1, 10));
  a.insert(std::make_pair(2, 20));

  std::multimap<int, int> b(++a.begin(), a.end());
  // the range holds the key 2
  assert(b.empty());
}
