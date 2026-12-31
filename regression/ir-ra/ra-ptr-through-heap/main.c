#include <assert.h>
#include <stddef.h>

void *__ESBMC_alloca(size_t);

int main(void)
{
  void **slots = __ESBMC_alloca(3 * sizeof(void *));
  char *buf = __ESBMC_alloca(3);
  buf[0] = 'x';
  slots[0] = buf;
  assert(slots[0] == buf);
  char *back = slots[0];
  assert(back[0] == 'x');
  return 0;
}
