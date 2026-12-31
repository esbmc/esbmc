#include <cassert>
#include <vector>

int main()
{
  const int data[2] = {1, 2};
  std::vector<int> v(1, 3);
  v.insert(v.begin(), data, data + 2);
  assert(v.size() == 3 && v[0] == 1 && v[1] == 2 && v[2] == 3);
}
