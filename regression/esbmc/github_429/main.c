/* GitHub #429: fatal and die are declared noreturn and have no body, so no
 * path goes on past a call to either. */
#include <assert.h>

int nondet_int(void);
_Noreturn void fatal(const char *msg);
__attribute__((noreturn)) void die(int code);

int main(void)
{
  int x = nondet_int();
  if (x > 100)
    fatal("too big");
  if (x < 0)
    die(1);
  assert(x >= 0 && x <= 100);
  return 0;
}
