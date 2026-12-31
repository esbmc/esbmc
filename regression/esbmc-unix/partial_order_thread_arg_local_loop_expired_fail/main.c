/* #10990: main signals go while the second instance is live, after the
 * first, which the thread points to, has ended. */
#include <pthread.h>
int go;
void *t(void *arg)
{
  __ESBMC_atomic_begin();
  if (go)
    *(int *)arg = 1;
  __ESBMC_atomic_end();
  return 0;
}
int main()
{
  pthread_t id;
  for (int i = 0; i < 2; ++i)
  {
    int v = 0;
    if (i == 0)
      pthread_create(&id, 0, t, &v);
    if (i == 1)
    {
      go = 1;
      go = 0;
    }
  }
  pthread_join(id, 0);
  return 0;
}
