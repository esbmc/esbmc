/* #13861: --goto2c leaves free to the C library: its body would call itself. */
#include <stdlib.h>

int main(void)
{
  void (*f)(void *) = free;
  f(malloc(1));
  return 0;
}
