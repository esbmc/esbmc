#include <cassert>
#include <memory>
#include <optional>

int main()
{
  std::optional<std::unique_ptr<int>> p = std::make_unique<int>(3);
  std::optional<std::unique_ptr<int>> q = std::move(p);
  assert(**q == 3);
  // The source of a move still has a value.
  assert(p.has_value() && !*p);
  std::unique_ptr<int> r = *std::move(q);
  assert(*r == 3);
  q = std::move(r);
  assert(**q == 3);
}
