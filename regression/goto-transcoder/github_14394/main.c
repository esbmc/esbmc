/* https://github.com/esbmc/esbmc/issues/14394
 * goto-cc main.c -o main.goto */
#include <errno.h>

int main(void)
{
  errno = 0;
  __CPROVER_assert(errno == 0, "errno is zero");
  errno = 5;
  __CPROVER_assert(errno == 5, "errno holds its last value");
  return 0;
}
