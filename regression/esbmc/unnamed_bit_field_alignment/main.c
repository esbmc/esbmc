/* An unnamed bit-field does not raise its record's alignment on x86. */
#include <stdint.h>

struct bits
{
  int : 20;
};

struct nested
{
  struct bits b[2];
  char c;
};

int main(void)
{
  struct bits b;
  struct nested n;
  __ESBMC_assert(_Alignof(struct bits) == 1, "bits");
  __ESBMC_assert(_Alignof(struct nested) == 1, "nested");
  __ESBMC_assert((uintptr_t)&n.b[1] - (uintptr_t)&n.b[0] == 3, "stride");
  __ESBMC_assert((uintptr_t)&b + sizeof(b) > (uintptr_t)&b, "no wrap");

  unsigned len = 2;
  struct nested v[len];
  v[1].c = 1;
  __ESBMC_assert(*(char *)&v[1].c == 1, "element");

  _BitInt(200) wide = 1;
  _BitInt(200) *p = &wide;
  __ESBMC_assert(*p == 1, "_BitInt");
  return 0;
}
