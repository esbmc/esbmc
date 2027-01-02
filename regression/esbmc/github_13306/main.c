#include <stdlib.h>

int main(void)
{
  int *p = malloc(sizeof *p);
  free(p);
  exit(0);
}
