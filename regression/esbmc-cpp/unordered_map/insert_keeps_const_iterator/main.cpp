#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> c;
  c.reserve(10);
  c.insert({1, 1});
  std::unordered_map<int, int>::const_iterator it = c.begin();
  std::unordered_map<int, int>::const_iterator end = c.end();
  c.insert({2, 2});
  assert(end == c.end());
  int n = 0;
  for (; it != end; ++it)
  {
    assert(it->first == 1 || it->first == 2);
    n++;
  }
  // Where the new element lands in the order is unspecified.
  assert(n == 1 || n == 2);
}
