#include <assert.h>
#include <stdio.h>

int main(void)
{
  char s[] = "hello";
  int n = printf("%s", s);
  assert(n == 4);
  return 0;
}
