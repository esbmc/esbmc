/* #10990: each iteration declares a new instance of the local, so the
 * thread's write to the first does not reach the second. */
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
      pthread_create(&id, 0, t, &v);
    else
      assert(v == 0);
  }
  pthread_join(id, 0);
  return 0;
}
