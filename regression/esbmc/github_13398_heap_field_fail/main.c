#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#define M(p) ((uintptr_t)(p) & ~(uintptr_t)3)
struct S
{
  uintptr_t f;
  int g;
};
int main(void)
{
  int x = 7, y = 8;
  struct S *s = malloc(sizeof *s);
  if (!s)
    return 0;
  s->f = M(&x);
  uintptr_t b[2] = {s->f, 0};
  s->f = M(&y);
  int *q = (int *)b[0];
  assert(*q == 8);
}
