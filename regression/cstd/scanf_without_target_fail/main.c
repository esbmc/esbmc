#include <assert.h>
#include <stdio.h>

int main(void)
{
  int r = scanf("%*d");
  assert(r == 0);
  return 0;
}
