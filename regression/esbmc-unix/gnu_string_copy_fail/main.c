#define _GNU_SOURCE
#include <string.h>

int main(void)
{
  char a[3];
  // writes four bytes
  stpncpy(a, "ab", 4);
}
