#include <assert.h>
#include <stdio.h>

int main(void)
{
  FILE *file = fopen("a", "r");
  if (!file)
    return 0;
  /* It returns -1 on an error. */
  assert(ftello(file) >= 0);
  return 0;
}
