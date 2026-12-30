#include <cassert>
#include <iterator>
#include <vector>

int main()
{
  std::vector<int> v(1);
  std::insert_iterator<std::vector<int>> i(v, v.begin());
  *i++ = 1;
  *i++ = 2;
  assert(v[0] == 2);
  return 0;
}
