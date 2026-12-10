#include <assert.h>
#include <stdint.h>
unsigned nondet_uint(void);

struct entry
{
  unsigned int v[2];
};

struct table
{
  struct entry e0, e1, e2, e3, e4, e5, e6, e7;
};

static const struct table t = {
  {{1, 2}},
  {{3, 4}},
  {{5, 6}},
  {{7, 8}},
  {{9, 10}},
  {{11, 12}},
  {{13, 14}},
  {{15, 16}}};

int main(void)
{
  unsigned k = nondet_uint() % 16;
  unsigned r = *(const unsigned *)((uintptr_t)&t + k * sizeof(unsigned));
  assert(r == k + 1);
  return 0;
}
