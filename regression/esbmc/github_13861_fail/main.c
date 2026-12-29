/* #13861: a use after a free through a function pointer. */
#include <stdlib.h>

int main(void)
{
  int *p = malloc(sizeof(int));
  if (!p)
    return 0;
  *p = 0;
  void (*f)(void *) = free;
  f(p);
  return *p;
}
