#include <string.h>

int main ()
{
  char str[] ="This is a simple string";
  char * pch;
  pch = strstr (str,"simple");
  strncpy (pch,"sample",5);
  // strncpy wrote "sampl" over "simpl", so the string did change.
  assert(!strcmp(str, "This is a simple string"));
  return 0;
}
