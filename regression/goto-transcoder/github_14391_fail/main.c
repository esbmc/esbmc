// #14391: the trailing array is bounded by the allocation, and an array before
// a declared member named like CBMC's padding keeps its declared bound.
#include <stdint.h>
#include <stdlib.h>

struct str
{
  size_t len;
  uint8_t bytes[1];
};

struct declared
{
  uint32_t bytes[1];
  uint32_t $pad1;
};

size_t nondet_size(void);

int main(void)
{
  size_t len = nondet_size();
  __CPROVER_assume(len >= 1 && len <= 8);
  struct str *s = malloc(sizeof(struct str) + len);
  struct declared *d = malloc(sizeof(struct declared));
  __CPROVER_assume(s != NULL && d != NULL);
  s->bytes[len + 8] = 0;
  d->bytes[len] = 0;
  return 0;
}
