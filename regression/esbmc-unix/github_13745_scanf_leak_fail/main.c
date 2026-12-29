#include <stdio.h>

int main(void)
{
  char *word;
  return sscanf("abc", "%ms", &word) != 1;
}
