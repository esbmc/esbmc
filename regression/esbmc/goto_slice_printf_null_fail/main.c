// --goto-slice keeps a printf whose result nothing reads: symex checks the
// pointer its %s reads.
#include <stdio.h>
int main(void)
{
  char *p = 0;
  printf("%s", p);
  return 0;
}
