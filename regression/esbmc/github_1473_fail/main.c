#include <stddef.h>

void *__ESBMC_memset(void *s, int c, size_t n);
void *__ESBMC_memcpy(void *dst, const void *src, size_t n);
void *__ESBMC_memmove(void *dst, const void *src, size_t n);
void *__ESBMC_memchr(const void *s, int c, size_t n);
int __ESBMC_memcmp(const void *a, const void *b, size_t n);
void __ESBMC_unreachable(void);
size_t nondet_size_t(void);

int main(void)
{
  int a[2], b[2] = {1, 2};
  char c[4] = {1, 2, 3, 4}, d[4] = {1, 2, 3, 4};
  size_t n = nondet_size_t();
  void *p;
  int r;

  __ESBMC_memset(a, 0, 12);

  __ESBMC_memcpy(a, b, 12);

  __ESBMC_memmove(b, a, 12);

  p = __ESBMC_memchr(c, 9, 8);

  r = __ESBMC_memcmp(c, d, n);

  __ESBMC_unreachable();

  return 0;
}
