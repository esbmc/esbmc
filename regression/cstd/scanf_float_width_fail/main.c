#include <stdio.h>

int main()
{
  float score;
  char name[100];
  /* The float is not checked, but the string after it still must be. */
  scanf("%5f %200s", &score, name);
  return 0;
}
