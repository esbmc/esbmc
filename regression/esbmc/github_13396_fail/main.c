#include <string.h>
int nondet_int(void);
int main(void)
{
  int len = (int)strlen(strerror(nondet_int()));
  int total = len + (2147483647 - 60);
  return total != 0;
}
