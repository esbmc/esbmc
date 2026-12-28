// #13750: an empty asm template runs no instruction, so a tied output gets its input and a "+" operand keeps its value.
#include <assert.h>

int g;

int main(void)
{
  int x = 7, y;
  __asm__ volatile("" : "=r"(y) : "0"(x));
  assert(y == 7);

  int a = 9, b;
  __asm__ volatile("" : [out] "=r"(b) : "[out]"(a));
  assert(b == 9);

  int z = 5;
  __asm__ volatile("" : "+r"(z));
  assert(z == 5);

  // Memory the text may write is not modeled: warn.
  __asm__ volatile("nop" : : : "memory");
  assert(g == 0);
  return 0;
}
