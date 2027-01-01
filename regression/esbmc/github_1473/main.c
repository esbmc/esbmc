#include <assert.h>
#include <stddef.h>

void *__ESBMC_memset(void *s, int c, size_t n);
void *__ESBMC_memcpy(void *dst, const void *src, size_t n);
void *__ESBMC_memmove(void *dst, const void *src, size_t n);
int __ESBMC_memcmp(const void *s1, const void *s2, size_t n);

size_t nondet_size(void);

int main(void)
{
  int a[2], b[2] = {1, 2};
  size_t n = nondet_size();
  __ESBMC_assume(n <= sizeof a);
  // A size that is not constant runs the library function instead.
  __ESBMC_memset(a, 0, n);
  __ESBMC_memset(a, 0, sizeof a);
  assert(a[0] == 0 && a[1] == 0);
  __ESBMC_memcpy(a, b, sizeof a);
  __ESBMC_memmove(b, a, sizeof b);
  assert(__ESBMC_memcmp(a, b, sizeof a) == 0);
  return 0;
}
