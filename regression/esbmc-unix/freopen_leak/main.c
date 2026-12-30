#include <stdio.h>
int main(void)
{
  FILE *f = fopen("a", "r");
  if (!f)
    return 0;
  // closes the old file even if it fails
  if (!freopen("b", "r", f))
    return 1;
  fclose(f);
}
