/* printf may write through its argument with a %n that symex cannot see in a
 * format that is not constant (C11 7.21.6.1p8) (#5369). */
#include <assert.h>
#include <stdio.h>

unsigned long nondet_ulong(void);
char nondet_char(void);

int main(void)
{
  int *p = (int *)nondet_ulong();
  char format[3] = {nondet_char(), nondet_char(), 0};
  int a = *p;
  printf(format, p);
  assert(a == *p);
  return 0;
}
