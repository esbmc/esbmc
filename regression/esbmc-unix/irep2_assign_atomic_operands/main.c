/* The initialiser of a C11 _Atomic global is lowered as an atomic store. */
#include <stdatomic.h>

atomic_int x = 7;

int main()
{
  return 0;
}
