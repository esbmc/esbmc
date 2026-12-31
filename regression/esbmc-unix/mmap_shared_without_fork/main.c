#define _GNU_SOURCE
#include <assert.h>
#include <sys/mman.h>
int main(void)
{
  int *p = mmap(
    0, sizeof(*p), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED)
    return 0;
  *p = 3;
  assert(*p == 3);
}
