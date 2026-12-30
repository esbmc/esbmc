#include <algorithm>
#include <cassert>

bool greater(int a, int b)
{
  return a > b;
}

int main()
{
  assert(std::max({1, 3, 2}, greater) == 3);
}
