/* GitHub #12908: %s prints an array up to its first NUL, not its size. */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  char src[8] = "ab";
  int count = -1;
  int n = printf("%s%n", src, &count);
  assert(n == 2);
  assert(count == 2);
  assert(printf("%.3s", src) == 2);

  char dest[16];
  n = snprintf(dest, sizeof dest, "%s", src);
  assert(n == 2);
  assert(dest[1] == 'b' && dest[2] == '\0');
  return 0;
}
