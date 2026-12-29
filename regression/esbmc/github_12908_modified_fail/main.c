/* GitHub #12908 */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  char src[3] = "ab";
  char dest[16];
  src[1] = '\0';
  int n = snprintf(dest, sizeof dest, "%s", src);
  assert(n != 1);
  return 0;
}
