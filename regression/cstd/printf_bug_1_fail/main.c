// As printf_bug_1: printf counts the newline it writes, so it returns 3, not 2.
#include <stdio.h>
#include <assert.h>
int main()
{
  char *s = "abcde123415";
  int x = printf("%.*s\n", 2, s);
  assert(x == 2);
}
