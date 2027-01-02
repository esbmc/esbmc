/* GitHub #12908: a literal prints from the pointer to the first NUL. */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  char dest[16];
  assert(snprintf(dest, sizeof dest, "%s", "a\0b") == 1);
  assert(printf("%.5s", &"abc"[1]) == 2);
  return 0;
}
