// As printf_bug_3, with the malloc result checked and the terminator copied.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main()
{
  char *s = (char *)malloc(100);
  if (s == NULL)
    return 0;
  strncpy(s, "runoob", 7);
  int x = printf("%s", s);
  free(s);
}
