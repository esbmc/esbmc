#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
struct S
{
  int x, y;
} *s;
void *work(void *arg)
{
  __ESBMC_assume(s->y == 1);
  int b = s->x;
  assert(b != 1);
  return 0;
}
int main(void)
{
  s = calloc(1, sizeof *s);
  if (!s)
    return 0;
  pthread_t t;
  pthread_create(&t, 0, work, 0);
  s->y = 1;
  s->x = 1;
}
