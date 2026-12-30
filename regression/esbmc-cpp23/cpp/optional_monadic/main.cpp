#include <cassert>
#include <memory>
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

  using P = std::unique_ptr<int>;
  std::optional<P> p = std::make_unique<int>(3);
  p = std::move(p).or_else([] { return std::optional<P>(); });
  auto same = [](P q) { return std::optional<P>(std::move(q)); };
  std::optional<P> q = std::move(p).and_then(same);
  assert(std::move(q).transform([](P r) { return *r; }) == 3);
}
