/* GitHub #12908 */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  signed char count[4] = {0};
  printf("abc%hhn", count);
  assert(count[0] == 3);
  return 0;
}
