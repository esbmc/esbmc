/* #12005: a function with no body cannot name an object with internal linkage
 * (C11 6.2.2p2) and may not modify a const one (C11 6.7.3p6), and a compiler
 * builtin writes no global. */
#include <assert.h>

void set(void);

static int hidden = 1;
static int viewed = 2;
const int fixed = 3;
const int *view = &viewed;
int written = 4;

int main(void)
{
  static int local = 5;
  set();
  assert(hidden == 1 && viewed == 2 && fixed == 3 && local == 5);
  written = 6;
  __builtin_ia32_rdtsc();
  assert(written == 6);
  return 0;
}
