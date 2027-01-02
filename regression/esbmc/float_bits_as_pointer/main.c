/* Read through a pointer to a pointer, a float keeps its bits. */
#include <assert.h>
#include <stdint.h>

double nondet_double(void);

struct pair
{
  int tag;
  double number;
};

union both
{
  double number;
  void *address;
};

int main(void)
{
  double d = 1.5;
  void *p = *(void **)&d;
  assert((uintptr_t)p == 0x3ff8000000000000);

  struct pair s = {1, -2.0};
  p = *(void **)&s.number;
  assert((uintptr_t)p == 0xc000000000000000);

  union both u;
  u.number = 1.5;
  assert((uintptr_t)u.address == 0x3ff8000000000000);

  double any = nondet_double();
  __ESBMC_assume(any > 1.0 && any < 2.0);
  p = *(void **)&any;
  assert(*(double *)&p == any);
  assert((uintptr_t)p >> 52 == 0x3ff);

  int x = 0;
  int *q = &x;
  double held = *(double *)&q;
  int *back = *(int **)&held;
  *back = 7;
  assert(x == 7);
  return 0;
}
