#include <cassert>
#include <utility>

int main()
{
  int a = 1;
  assert(std::exchange(a, 5) == 5);
}
