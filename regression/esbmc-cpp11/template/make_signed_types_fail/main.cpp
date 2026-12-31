#include <cassert>
#include <type_traits>

int main()
{
  assert(!std::is_integral<char16_t>::value);
}
