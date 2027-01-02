#include <stdlib.h>

int main(void)
{
  char *p;
  for (int i = 0; i < 3; i++)
  {
    p = malloc(1);
    free(p);
  }
  p = malloc(1);
  free(p);
  return 0;
}
