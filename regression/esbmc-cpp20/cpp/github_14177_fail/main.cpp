#include <cassert>
#include <compare>
#include <tuple>

int main()
{
  int a = 1, b = 2, c = 1, d = 3;
  assert((std::tie(a, b) <=> std::tie(c, d)) > 0);
}
