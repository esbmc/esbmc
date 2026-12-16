#include <stdio.h>

int main()
{
  char m[3][100];
  /* %99s fits a row of 100 bytes; the check used to size m (3 rows). */
  scanf("%99s", m[0]);
  return 0;
}
