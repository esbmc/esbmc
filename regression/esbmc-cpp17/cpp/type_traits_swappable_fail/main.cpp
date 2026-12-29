#include <cassert>
#include <type_traits>

int main()
{
  assert(std::is_swappable_v<int> && std::is_empty_v<int>);
}
