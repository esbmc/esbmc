// The buffer that sprintf writes does not decide whether the loop ends.
#include <stdio.h>

int main(void)
{
  char b[4] = "0";
  int x = 1;
  while (x)
    sprintf(b, "%d", 7);
  return 0;
}
