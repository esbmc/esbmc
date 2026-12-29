/* A device register may change between two volatile reads (C11 6.7.3p7), so
 * they must not share a value (#5369). */
#include <assert.h>

struct regs
{
  volatile unsigned status;
};
unsigned long nondet_ulong(void);

int main(void)
{
  struct regs *dev = (struct regs *)nondet_ulong();
  unsigned a = dev->status;
  unsigned b = dev->status;
  assert(a == b);
  return 0;
}
