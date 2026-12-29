#include <assert.h>
#include <stdlib.h>
void handler(void)
{
  assert(0);
}
int main(void)
{
  at_quick_exit(handler);
  quick_exit(EXIT_SUCCESS);
}
