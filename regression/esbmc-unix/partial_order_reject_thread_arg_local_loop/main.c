/* #10990: each iteration declares a new instance of the local. */
#include <pthread.h>
void *t(void *arg)
{
  *(int *)arg = 1;
  return 0;
}
int main()
{
  pthread_t id[2];
  for (int i = 0; i < 2; ++i)
  {
    int v = 0;
    pthread_create(&id[i], 0, t, &v);
    pthread_join(id[i], 0);
  }
  return 0;
}
