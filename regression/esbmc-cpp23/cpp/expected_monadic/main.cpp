#include <cassert>
#include <expected>

using Result = std::expected<int, char>;

Result half(int x)
{
  if (x % 2)
    return std::unexpected('o');
  return x / 2;
}

int main()
{
  auto plus = [](int x) { return x + 0.5; };
  assert(half(8).and_then(half).transform(plus).value() == 2.5);
  assert(half(6).and_then(half).transform(plus).error() == 'o');

  Result e = half(3);
  assert(e.or_else([](char) -> Result { return 9; }).value() == 9);
  assert(e.transform_error([](char c) { return c + 1; }).error() == 'o' + 1);
  assert(e.error_or('n') == 'o' && half(2).error_or('n') == 'n');
}
