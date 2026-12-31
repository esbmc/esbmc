#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

struct __attribute__((packed)) S
{
  char c[8];
  int i;
};
union __attribute__((packed)) U
{
  int i;
  char c[21];
};

int main(void)
{
  struct S *s = malloc(sizeof(struct S));
  union U *u = malloc(sizeof(union U));
  if (!s || !u)
    return 0;
  assert((uintptr_t)s % 16 == 0 && (uintptr_t)u % 16 == 0);
  *(double *)s = 1.0;
  *(double *)u = 1.0;
}
