/* The NULL checks of *p and *r get a row each (#13099). The model of sprintf
 * writes one byte at a time; its checks are not about a pointer of the program
 * and share their rows. */
#include <stdio.h>

int nondet_int(void);

int main(void)
{
  int x = 1;
  int *p = nondet_int() ? &x : 0;
  int *r = nondet_int() ? &x : 0;
  char d[8];
  sprintf(d, "%d", 1234);
  if (p && r)
    return *p + *r;
  return 0;
}
