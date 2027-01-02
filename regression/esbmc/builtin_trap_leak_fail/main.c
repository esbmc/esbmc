// __builtin_trap ends the program like abort(), so memory still allocated on
// the trapping path is reported as leaked.
#include <stdlib.h>
int nondet_int();
int main()
{
  int *p = malloc(sizeof(int));
  if (nondet_int())
    __builtin_trap();
  free(p);
  return 0;
}
