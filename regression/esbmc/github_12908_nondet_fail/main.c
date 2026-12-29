/* GitHub #12908: an element that may be NUL leaves the length unknown. */
#include <assert.h>
#include <stdio.h>

_Bool nondet_bool(void);

int main(void)
{
  char src[4] = "abc";
  if (nondet_bool())
    src[1] = '\0';
  assert(printf("%.3s", src) == 3);
  return 0;
}
