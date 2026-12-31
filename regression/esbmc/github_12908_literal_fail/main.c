/* GitHub #12908 */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  char dest[16];
  int n = snprintf(dest, sizeof dest, "%s", &"abc"[1]);
  assert(n != 2);
  return 0;
}
