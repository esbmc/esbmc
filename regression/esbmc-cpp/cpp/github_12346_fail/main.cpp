// Issue #12346
#include <cassert>
#include <cstddef>
#include <utility>
int main()
{
  std::in_place_type_t<int> const type_tag{};
  static_cast<void>(type_tag);
  static_cast<void>(std::in_place_index<1>);
  assert(0);
  return 0;
}
