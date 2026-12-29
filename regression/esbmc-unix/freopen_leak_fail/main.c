#include <stdio.h>
int main(void)
{
  FILE *f = fopen("a", "r");
  if (!f)
    return 0;
  freopen("b", "r", f);
  // closed already if that failed
  fclose(f);
}
