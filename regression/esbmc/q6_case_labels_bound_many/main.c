#include <stdint.h>
/* More labels than the walk of the path guard visits. */
#define C4(x) case x: case x + 1: case x + 2: case x + 3:
#define C16(x) C4(x) C4(x + 4) C4(x + 8) C4(x + 12)
#define C64(x) C16(x) C16(x + 16) C16(x + 32) C16(x + 48)
int g[200];
int main(void)
{
  g[199] = 7;
  int i = __VERIFIER_nondet_int();
  int s = 0;
  switch (i)
  {
    C64(0) C64(64) C64(128)
    s = *(int *)((uintptr_t)g + 4 * i);
  }
  __ESBMC_assert(s == 0, "g[199] has no label");
  return 0;
}
