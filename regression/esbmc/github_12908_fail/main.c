/* GitHub #12908 */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  char src[8] = "ab";
  char dest[16];
  int n = snprintf(dest, sizeof dest, "%s", src);
  printf("Chars written: %d\n", n);
  assert(0);
  return 0;
}
