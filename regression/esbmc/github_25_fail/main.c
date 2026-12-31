#include <assert.h>

int main(void)
{
  int x = 0;
  __atomic_store_n(&x, 5, __ATOMIC_SEQ_CST);
  int y = __atomic_load_n(&x, __ATOMIC_SEQ_CST);
  assert(y == 0);
  return 0;
}
