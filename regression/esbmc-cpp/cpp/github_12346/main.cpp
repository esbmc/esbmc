// Issue #12346
#include <cassert>
#include <cstddef>
#include <utility>
int main()
{
  std::in_place_type_t<int> const type_tag{};
  std::in_place_index_t<0U> const index_tag{};
  static_cast<void>(type_tag);
  static_cast<void>(index_tag);
  static_cast<void>(std::in_place);
  static_cast<void>(std::in_place_type<int>);
  static_cast<void>(std::in_place_index<1>);
  return 0;
}
