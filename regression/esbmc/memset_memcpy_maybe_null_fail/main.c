#include <stdlib.h>
#include <string.h>

struct bucket
{
  int *head;
  unsigned count;
};

int main(void)
{
  struct bucket *b = malloc(sizeof *b);
  struct bucket *copy = malloc(sizeof *copy);
  if (!b || !copy)
    exit(1);

  memset(b, 0, sizeof *b);
  b->count++;
  unsigned n = 0;
  while (b->count != 1)
    n++;

  memcpy(copy, b, sizeof *copy);
  while (copy->count != 1)
    n++;

  __ESBMC_assert(n == 1, "neither loop is entered");
  free(b);
  free(copy);
  return 0;
}
