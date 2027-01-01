#include <assert.h>
#include <limits.h>
#include <stdio.h>

int main(void)
{
  int c = getchar();
  assert(c != EOF);
  assert(c <= SCHAR_MAX);
  return 0;
}
