#include <cassert>
#include <expected>

int main()
{
  std::expected<int, char> e = std::unexpected('x');
  int v = e.value();
}
