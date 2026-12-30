#include <assert.h>
#include <stdlib.h>
int n;
void first(void)
{
  assert(n == 1);
}
void second(void)
{
  n++;
}
void not_run(void)
{
  assert(0);
}
int main(void)
{
  atexit(not_run);
  // in reverse order
  at_quick_exit(first);
  at_quick_exit(second);
  quick_exit(EXIT_SUCCESS);
  assert(0);
}
