/* Inline assembly may write memory, which its GOTO program does not show
 * (#5369). */
#include <assert.h>

unsigned long nondet_ulong(void);

int main(void)
{
  int *p = (int *)nondet_ulong();
  int a = *p;
  __asm__ volatile("" : : "r"(p) : "memory");
  int b = *p;
  assert(a == b);
  return 0;
}
