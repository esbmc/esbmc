#include <array>
#include <cassert>
#include <compare>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

struct Version
{
  std::string name;
  std::pair<int, int> number;
  auto operator<=>(const Version &) const = default;
};

int main()
{
  std::string a = "ab", b = "ac";
  assert((a <=> b) < 0 && (b <=> a) > 0 && (a <=> "ab") == 0);
  std::string_view v = a, w = b;
  assert((v <=> w) < 0);

  std::tuple<int, char> t{1, 'b'}, u{1, 'a'};
  assert((t <=> u) > 0);
  std::array<int, 2> c{1, 2}, d{1, 2};
  assert((c <=> d) == 0);
  std::vector<int> x{1, 2}, y{1};
  assert((x <=> y) > 0);

  Version one{"a", {1, 2}}, two{"a", {1, 3}};
  assert((one <=> two) < 0 && one < two);
}
