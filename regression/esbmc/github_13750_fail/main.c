// #13750: an asm output operand holds whatever the assembly leaves in it, not its old value.
#include <assert.h>

int main(void)
{
  int x = 0;
  __asm__ volatile("" : "=r"(x));
  assert(x == 0);
  return 0;
}
