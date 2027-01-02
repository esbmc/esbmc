#include <assert.h>
#include <stdio.h>

/* C17 7.21.6.2p16: the result is the number of items assigned, or EOF. */
int main(void)
{
  int r = scanf("%*d");
  assert(r == 0 || r == EOF);
  r = sscanf("abc", "abc");
  assert(r == 0 || r == EOF);
  r = fscanf(stdin, " ");
  assert(r == 0 || r == EOF);
  return 0;
}
