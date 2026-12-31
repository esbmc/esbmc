/* GitHub #12908: %hhn stores into a char array, whatever it holds. */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  signed char count[4] = {0};
  printf("abc%hhn", count);
  assert(count[0] == 0);
  return 0;
}
