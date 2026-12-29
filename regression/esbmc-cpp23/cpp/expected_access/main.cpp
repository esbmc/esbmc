#include <cassert>
#include <expected>

std::expected<int, char> half(int x)
{
  if (x % 2)
    return std::unexpected('o');
  return x / 2;
}

int main()
{
  assert(half(4).value() == 2 && *half(6) == 3 && half(1).error() == 'o');
  try
  {
    half(3).value();
    assert(false);
  }
  catch (std::bad_expected_access<char> &e)
  {
    assert(e.error() == 'o');
  }

  constexpr std::expected<int, char> c = 5;
  static_assert(*c == 5 && c.value() == 5);
}
