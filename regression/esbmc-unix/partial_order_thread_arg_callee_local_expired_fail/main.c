/* #10990: the thread may write the spawner's local after it returns. */
#include <pthread.h>
pthread_t id;
void *t(void *arg)
{
  *(int *)arg = 1;
  return 0;
}
void spawn(void)
{
  int v = 0;
  pthread_create(&id, 0, t, &v);
}
int main()
{
  spawn();
  pthread_join(id, 0);
  return 0;
}
