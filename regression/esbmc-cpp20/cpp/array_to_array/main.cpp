#include <array>
#include <cassert>
#include <memory>
#include <utility>

int main()
{
  auto a = std::to_array({1, 2, 3});
  static_assert(a.size() == 3);
  assert(a[0] == 1 && a[2] == 3);

  const char text[] = "ab";
  std::array<char, 3> b = std::to_array(text);
  assert(b[1] == 'b' && b[2] == '\0');

  std::unique_ptr<int> p[1] = {std::make_unique<int>(4)};
  auto c = std::to_array(std::move(p));
  assert(*c[0] == 4 && !p[0]);
}
