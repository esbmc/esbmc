/* #10990: each call of the spawner gives its parameter a new lifetime. */
#include <pthread.h>
void *t(void *arg)
{
  *(int *)arg += 1;
  return 0;
}
void run(int v)
{
  pthread_t id;
  pthread_create(&id, 0, t, &v);
  pthread_join(id, 0);
}
int main()
{
  run(1);
  run(2);
  return 0;
}
