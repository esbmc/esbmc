#include <cassert>
#include <type_traits>

enum class colour : short
{
  red
};

template <class T, class U>
constexpr bool same = std::is_same<T, U>::value;

int main()
{
  static_assert(same<std::make_unsigned_t<char>, unsigned char>, "");
  static_assert(same<std::make_signed_t<const unsigned>, const int>, "");
  static_assert(same<std::make_unsigned_t<colour>, unsigned short>, "");
  static_assert(same<std::make_signed_t<char32_t>, int>, "");
  static_assert(sizeof(std::make_signed_t<wchar_t>) == sizeof(wchar_t), "");

  char c = -1;
  assert(static_cast<std::make_unsigned_t<char>>(c) == 255);
  assert(std::is_integral<char16_t>::value);
}
