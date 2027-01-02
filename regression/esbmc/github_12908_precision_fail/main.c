/* GitHub #12908: %.3s may read an array of 3 without a NUL. */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  char src[3] = {'a', 'b', 'c'};
  int n = printf("%.3s", src);
  assert(n != 3);
  return 0;
}
