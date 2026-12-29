#include <cassert>
#include <string_view>

int main()
{
  using namespace std::string_view_literals;
  constexpr auto v = "ab\0c"sv;
  static_assert(v.size() == 4);
  assert(v[3] == 'c' && v.substr(0, 2) == "ab"sv);
}
