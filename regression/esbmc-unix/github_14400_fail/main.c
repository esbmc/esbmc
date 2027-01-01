/* esbmc/esbmc#14400: x is not 1 fails only in a schedule after the
   violated one, so the schedules explored so far do not pass it. */
#include <pthread.h>
int x, y;
void *t(void *arg)
{
  y = 1;
  __ESBMC_assert(x != 1, "x is not 1");
  return 0;
}
int main(void)
{
  pthread_t p;
  pthread_create(&p, 0, t, 0);
  __ESBMC_assert(y != 1, "y is not 1");
  x = 1;
  return 0;
}
