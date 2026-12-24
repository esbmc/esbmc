#include <stdlib.h>

/* github #13181: realloc of a variable holding NULL behaves as malloc. */
int main(void)
{
  int *p = NULL;
  p = realloc(p, 8 * sizeof(int));
  if (!p)
    return 0;
  free(p);
  return 0;
}
