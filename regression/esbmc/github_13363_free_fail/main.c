#include <stdlib.h>

int main(void)
{
  char *p = malloc(2);
  if (p)
    free(p + 1);
  return 0;
}
