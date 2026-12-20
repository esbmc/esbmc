#include <assert.h>
#include <stdio.h>

int main(void)
{
  char s[4];
  int n = printf("%s", s);
  assert(n <= 3);
  return 0;
}
