// https://github.com/esbmc/esbmc/issues/12347
#include <cassert>
#include <cstdint>
#include <utility>
union U
{
  std::uint32_t small;
  std::uint64_t big;
};
int main()
{
  U a;
  a.big = 0x123456789ULL;
  U b;
  b = a;
  assert(b.big == 0x123456789ULL);
  U c;
  c = std::move(b);
  assert(c.big == 0x123456788ULL);
  return 0;
}
