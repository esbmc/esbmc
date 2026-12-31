#include <stdlib.h>

int main(void)
{
  int *p = NULL;
  int *q = realloc(p, 0);
  free(q);
  return 0;
}
