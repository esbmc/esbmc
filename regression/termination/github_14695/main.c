// The second iteration reads the '7' that sprintf stored in b and leaves.
#include <stdio.h>

int main(void)
{
  char b[4] = "0";
  int x = 1;
  while (x)
  {
    if (b[0] == '7')
      x = 0;
    sprintf(b, "%d", 7);
  }
  return 0;
}
