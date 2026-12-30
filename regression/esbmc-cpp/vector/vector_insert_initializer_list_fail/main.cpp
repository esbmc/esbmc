#include <cassert>
#include <vector>

int main()
{
  std::vector<int> v = {1, 4};
  v.insert(v.begin() + 1, {2, 3});
  assert(v[3] == 3);
}
