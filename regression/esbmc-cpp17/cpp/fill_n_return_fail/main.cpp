#include <algorithm>
#include <cassert>

int main()
{
  int data[3] = {};
  int *end = std::fill_n(data, 2, 7);
  assert(data[0] == 7 && data[1] == 7 && data[2] == 0);
  assert(std::fill_n(end, -1, 0) == end);
  assert(end == data + 3);
}
