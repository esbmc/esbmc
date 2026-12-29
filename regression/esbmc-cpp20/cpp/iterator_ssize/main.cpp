#include <cassert>
#include <iterator>
#include <type_traits>
#include <vector>

int main()
{
  std::vector<int> v;
  int a[4];
  static_assert(std::is_signed_v<decltype(std::ssize(v))>);
  assert(std::ssize(a) == 4);

  // size() - 1 would wrap here
  for (std::ptrdiff_t i = 0; i < std::ssize(v) - 1; ++i)
    assert(false);
}
