#include <stdlib.h>
#include <string.h>

int nondet_int(void);

int main(void)
{
  int first = nondet_int();
  int second = nondet_int();
  size_t len = strlen(strerror(first));
  __ESBMC_assume(len < 5 && strlen(strerror(second)) < 5);
  char *copy = malloc(len + 1);
  if (copy == NULL)
    return 1;
  strcpy(copy, strerror(first));
  free(copy);
  return 0;
}
