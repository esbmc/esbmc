#include <stdint.h>
/* No address in the sum: simplifying it must not double at each level. */
int main(void)
{
  uint64_t h, a, b, c;
  unsigned d;
  uint64_t r = ((c - ((b - ((a - ((c - ((b - ((a - ((c - ((b - ((a - ((c - ((b
    - ((a - ((c - ((b - ((a - ((c - ((b - ((a - ((c - ((b - ((a - ((c - ((b -
    ((a - ((c - ((b - ((a - ((c - ((b - ((a - h * 3) - (uint64_t)d) * 3) -
    (uint64_t)d) * 3) - (uint64_t)d) * 3) - (uint64_t)d) * 3) - (uint64_t)d) *
    3) - (uint64_t)d) * 3) - (uint64_t)d) * 3) - (uint64_t)d) * 3) -
    (uint64_t)d) * 3) - (uint64_t)d) * 3) - (uint64_t)d) * 3) - (uint64_t)d) *
    3) - (uint64_t)d) * 3) - (uint64_t)d) * 3) - (uint64_t)d) * 3) -
    (uint64_t)d) * 3) - (uint64_t)d) * 3) - (uint64_t)d) * 3) - (uint64_t)d) *
    3) - (uint64_t)d) * 3) - (uint64_t)d) * 3) - (uint64_t)d) * 3) -
    (uint64_t)d) * 3) - (uint64_t)d) * 3) - (uint64_t)d) * 3) - (uint64_t)d) *
    3) - (uint64_t)d) * 3) - (uint64_t)d) * 3) - (uint64_t)d) * 3) -
    (uint64_t)d);
  __ESBMC_assert((r & 0) == 0, "holds for any r");
  return 0;
}
