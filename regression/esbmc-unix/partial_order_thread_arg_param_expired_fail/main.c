/* #10990: the thread may write the spawner's parameter after it returns. */
#include <pthread.h>
pthread_t id;
void *t(void *arg)
{
  *(int *)arg = 1;
  return 0;
}
void spawn(int v)
{
  pthread_create(&id, 0, t, &v);
}
int main()
{
  spawn(0);
  pthread_join(id, 0);
  return 0;
}
