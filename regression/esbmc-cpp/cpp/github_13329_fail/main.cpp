#include <cassert>
#include <tuple>

int main()
{
  int a = 1, b = 2;
  std::get<1>(std::tie(a, b)) = 7;
  assert(b == 2); // the write goes through the reference
}
