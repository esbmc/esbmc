/* #10990: the second instance starts at 1, so its thread leaves 2. */
#include <pthread.h>
#include <assert.h>
void *t(void *arg)
{
  *(int *)arg += 1;
  return 0;
}
int main()
{
  pthread_t id[2];
  for (int i = 0; i < 2; ++i)
  {
    int v = i;
    pthread_create(&id[i], 0, t, &v);
    pthread_join(id[i], 0);
    assert(v == 1);
  }
  return 0;
}
