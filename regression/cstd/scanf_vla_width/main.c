#include <stdio.h>

int main()
{
  int n = 100;
  char buf[n];
  /* A VLA has no constant size to check the width against. */
  scanf("%5s", buf);
  return 0;
}
