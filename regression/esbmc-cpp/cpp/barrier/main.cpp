#include <barrier>
#include <cassert>
#include <utility>

int main()
{
  int phases = 0;
  std::barrier b(2, [&phases]() noexcept { phases++; });
  auto token = b.arrive();
  b.arrive_and_drop();
  b.wait(std::move(token));
  assert(phases == 1);
  b.arrive_and_wait();
  b.arrive_and_wait();
  assert(phases == 3);
  static_assert(std::barrier<>::max() > 0);
}
