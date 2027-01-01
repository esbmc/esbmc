#include <cassert>
#include <bit>
#include <cstdint>

int main()
{
  assert(std::countl_one(std::uint8_t(0xf0)) == 4);
  assert(std::countl_one(0u) == 0 && std::countl_one(~0u) == 32);
  assert(std::countr_one(std::uint16_t(0x17)) == 3);
  assert(std::countr_one(std::uint8_t(0xff)) == 8);
}
