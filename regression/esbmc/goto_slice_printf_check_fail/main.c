// --printf-check checks %s for a NUL even under --no-pointer-check.
#include <stdio.h>
int main(void)
{
  char tag[3] = {'a', 'b', 'c'};
  printf("%s\n", tag);
  return 0;
}
