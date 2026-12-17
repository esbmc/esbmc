/* #10990: the thread writes the first instance only while main signals go,
 * which it does while that instance is live. */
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
    if (i == 0)
    {
      go = 1;
      go = 0;
    }
  }
  pthread_join(id, 0);
  return 0;
}
