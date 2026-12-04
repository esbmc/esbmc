#include <assert.h>
#include <stdint.h>

struct regs
{
  unsigned int a, b, c, d;
};
struct regs r[2];
unsigned int nondet_uint();

static unsigned int get(const struct regs *p, unsigned int k)
{
  switch (k)
  {
  case 0:
    return p->a;
  case 1:
    return p->b;
  case 2:
    return p->c;
  default:
    return p->d;
  }
}

int main()
{
  unsigned int j = nondet_uint();
  unsigned int k = nondet_uint();
  __ESBMC_assume(j < 2 && k < 4);
  uintptr_t base = (uintptr_t)r + j * sizeof(struct regs);
  unsigned int next = (k + 1) % 4;
  *(unsigned int *)(base + 4 * k) = 0x11223344u;
  *(unsigned int *)(base + 4 * next) = 0x55667788u;
  assert(get(&r[j], k) == 0x55667788u);
  assert(get(&r[j], next) == 0x55667788u);
  assert(get(&r[j], (k + 2) % 4) == 0 && get(&r[j], (k + 3) % 4) == 0);
  assert(r[1 - j].a == 0 && r[1 - j].d == 0);
  return 0;
}
