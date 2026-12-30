#include <array>
#include <cassert>
#include <span>
#include <type_traits>
#include <vector>

int sum(std::span<const int> s)
{
  int r = 0;
  for (int x : s)
    r += x;
  return r;
}

int main()
{
  std::vector<int> v{1, 2, 3};
  const std::vector<int> w{3, 4};
  assert(sum(v) == 6 && sum(w) == 7);

  std::span<int> s(v);
  assert(sum(s) == 6);
  s[0] = 5;
  assert(v[0] == 5);
  assert(*s.rbegin() == 3);

  std::span d(w);
  assert(d.size() == 2 && d[1] == 4);

  using V = std::vector<int>;
  static_assert(!std::is_constructible_v<std::span<int>, V>);
  static_assert(std::is_constructible_v<std::span<const int>, V>);
  static_assert(!std::is_convertible_v<V &, std::span<int, 3>>);
  assert((std::span<int, 3>(v)[2] == 3));

  std::array<int, 3> a{1, 2, 3};
  std::span<int, 3> t(a);
  assert(t.first<2>().size() == 2);
  assert(t.last<1>()[0] == 3);
  assert(t.subspan<1>()[0] == 2);
  assert((t.subspan<1, 1>().size() == 1));
  assert(std::as_bytes(t).size() == 3 * sizeof(int));
}
