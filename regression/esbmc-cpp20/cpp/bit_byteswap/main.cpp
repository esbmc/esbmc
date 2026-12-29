#include <bit>
#include <cassert>
#include <cstdint>

unsigned long long nondet_ulonglong();

int main()
{
  assert(std::byteswap(std::uint16_t(0x1234)) == 0x3412);
  assert(std::byteswap(std::uint32_t(0x12345678)) == 0x78563412);
  assert(std::byteswap(std::int8_t(-3)) == -3);

  unsigned long long x = nondet_ulonglong();
  assert(std::byteswap(std::byteswap(x)) == x);
}
