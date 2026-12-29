#include <cassert>
#include <optional>

int main()
{
  std::optional<int> a = 3;
  auto twice = [](int x) { return x * 2; };
  auto big = [](int x) { return x > 5 ? std::optional<int>(x) : std::nullopt; };
  assert(a.transform(twice).value() == 6);
  assert(!a.and_then(big));
  assert(a.transform(twice).and_then(big) == 6);

  auto one = [] { return std::optional<int>(1); };
  assert(a.and_then(big).or_else(one) == 1);
}
