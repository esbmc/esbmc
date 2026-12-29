#include <cassert>
#include <expected>

int main()
{
  std::expected<int, char> a = 3;
  a = std::unexpected('x');
  assert(a.has_value());
}
