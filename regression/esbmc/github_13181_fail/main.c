#include <stdlib.h>
int main(void)
{
  int *p = NULL;
  p = realloc(p, 8 * sizeof(int));
  if (!p)
    return 0;
  return 0; /* leaks p */
}
