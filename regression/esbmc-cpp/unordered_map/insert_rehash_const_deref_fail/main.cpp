#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> c;
  c.insert({1, 1});
  std::unordered_map<int, int>::const_iterator it = c.cbegin();
  c.insert({2, 2}); // may rehash
  assert(it->first == 1);
}
