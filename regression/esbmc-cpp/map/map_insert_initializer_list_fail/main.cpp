#include <cassert>
#include <map>

int main()
{
  std::map<int, int> m = {{1, 10}};
  m.insert({{1, 11}});
  // the element with the same key is kept
  assert(m.begin()->second == 11);
}
