#include <assert.h>
#include <stdio.h>

int main(void)
{
  char s[] = "hello";
  int n = printf("%s", s);
  assert(n == 5);

  char e[] = "";
  int m = printf("%s", e);
  assert(m == 0);
  return 0;
}
