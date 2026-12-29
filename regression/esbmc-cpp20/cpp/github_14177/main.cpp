#include <cassert>
#include <compare>
#include <tuple>
#include <utility>

struct version
{
  int major;
  int minor;
  auto operator<=>(const version &o) const
  {
    return std::tie(major, minor) <=> std::tie(o.major, o.minor);
  }
};

int main()
{
  int a = 1, b = 2, c = 1, d = 3;
  assert((std::tie(a, b) <=> std::tie(c, d)) < 0);
  assert((std::tie(a, b) <=> std::tuple<int, long>(1, 2)) == 0);
  std::pair<int &, int &> p(a, d), q(c, b);
  assert((p <=> q) > 0);
  assert((version{2, 1} <=> version{1, 7}) > 0);
}
