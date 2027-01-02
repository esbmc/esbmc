#include <assert.h>
#include <stdint.h>
#include <string.h>
int main(void)
{
  int x = 7;
  int *p = &x, *q;
  uintptr_t w;
  memcpy(&w, &p, sizeof w);
  memcpy(&q, &w, sizeof q);
  *q = 8;
  assert(x == 7);
}
