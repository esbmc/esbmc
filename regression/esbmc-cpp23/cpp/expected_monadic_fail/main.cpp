#include <cassert>
#include <expected>

int main()
{
  std::expected<int, char> e = std::unexpected('x');
  bool called = false;
  e.transform([&](int x) { return called = true; });
  assert(called);
}
