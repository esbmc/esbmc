/* #10990: the thread may write the first instance before main reads it. */
#include <pthread.h>
#include <assert.h>
void *t(void *arg)
{
  *(int *)arg = 1;
  return 0;
}
int main()
{
  pthread_t id;
  for (int i = 0; i < 2; ++i)
  {
    int v = 0;
    if (i == 0)
    {
      pthread_create(&id, 0, t, &v);
      assert(v == 0);
    }
  }
  pthread_join(id, 0);
  return 0;
}
