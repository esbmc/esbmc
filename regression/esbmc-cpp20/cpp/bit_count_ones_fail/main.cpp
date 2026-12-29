#include <cassert>
#include <bit>
#include <cstdint>

int main()
{
  assert(std::countl_one(std::uint8_t(0xf0)) == 28);
}
