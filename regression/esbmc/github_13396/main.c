#include <stdlib.h>
#include <string.h>
int nondet_int(void);
int main(void)
{
  int errnum = nondet_int();
  size_t len = strlen(strerror(errnum));
  __ESBMC_assume(len < 8);
  char *copy = malloc(len + 1);
  if (copy == NULL)
    return 1;
  strcpy(copy, strerror(errnum));
  __ESBMC_assert(strlen(copy) == len, "copy");
  free(copy);
  return 0;
}
