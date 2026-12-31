#include <stdio.h>

int main()
{
  int n = 100;
  char buf[n];
  char tag[10];
  /* The VLA is skipped, but %20s still overruns the 10-byte tag. */
  scanf("%5s %20s", buf, tag);
  return 0;
}
