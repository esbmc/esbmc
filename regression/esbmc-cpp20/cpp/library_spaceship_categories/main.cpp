#include <array>
#include <cassert>
#include <compare>
#include <type_traits>
#include <utility>
#include <vector>

struct Plain
{
  int x;
};

struct Less
{
  int x;
  bool operator<(const Less &o) const
  {
    return x < o.x;
  }
};

int main()
{
  // Without a comparison there is no <=>, but the containers still work.
  std::vector<Plain> v(1);
  std::array<Plain, 1> a{};
  assert(v.size() == a.size());

  std::pair<Less, int> p{{1}, 2}, q{{1}, 3};
  assert((p <=> q) < 0);
  static_assert(std::is_same_v<decltype(p <=> q), std::weak_ordering>);

  std::pair<int, double> r{1, 2.0};
  assert((r <=> r) == 0);
  static_assert(std::is_same_v<decltype(r <=> r), std::partial_ordering>);
  assert(std::compare_three_way{}(1, 2) < 0);
}
