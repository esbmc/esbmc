/* #10990: the thread writes a local of main whose block has ended. */
#include <pthread.h>
void *t(void *arg)
{
  *(int *)arg = 2;
  return 0;
}
int main()
{
  pthread_t id;
  {
    int v = 1;
    pthread_create(&id, 0, t, &v);
  }
  pthread_join(id, 0);
  return 0;
}
