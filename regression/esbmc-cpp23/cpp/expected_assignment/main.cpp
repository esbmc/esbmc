#include <cassert>
#include <expected>

int main()
{
  std::expected<int, char> a = 3, b = 4;
  assert(a != b && a == 3);
  a = b;
  assert(a == b && *a == 4);
  a = std::unexpected('x');
  assert(a == std::unexpected('x') && a != b && !(a == 4));
  b.swap(a);
  assert(!b && *a == 4);
  b = 7;
  assert(b == 7);
  assert(b.emplace(8) == 8 && *b == 8);
}
