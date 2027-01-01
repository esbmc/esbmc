#include <cassert>
#include <type_traits>
#include <memory>

int main()
{
  static_assert(std::is_same_v<std::bool_constant<true>, std::true_type>);
  static_assert(std::is_swappable_with<int &, int &>::value);
  static_assert(std::is_nothrow_swappable_with<int &, int &>::value);
  static_assert(!std::is_swappable_with<int, int>::value);
  using traits = std::pointer_traits<int *>;
  static_assert(std::is_same_v<traits::rebind<char>, char *>);
  int value = 42;
  assert(traits::pointer_to(value) == &value);

  alignas(8) unsigned char storage[16];
  void *ptr = storage + 1;
  std::size_t space = 15;
  void *result = std::align(8, 8, ptr, space);
  assert(result == storage + 8 && ptr == result && space == 8);
  assert(std::align(8, 9, ptr, space) == nullptr);
  assert(ptr == storage + 8 && space == 8);
  assert(space == 15);
}
