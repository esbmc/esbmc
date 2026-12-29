#include <assert.h>
#include <stddef.h>

void *__ESBMC_alloca(size_t);

int main(void)
{
  void **slots = __ESBMC_alloca(3 * sizeof(void *));
  char *buf = __ESBMC_alloca(3);
  slots[0] = buf;
  assert(slots[0] != buf);
  return 0;
}
