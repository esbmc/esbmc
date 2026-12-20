/* #10990: main reads its local while the thread may write it. */
#include <pthread.h>
void *t(void *arg)
{
  *(int *)arg = 2;
  return 0;
}
int main()
{
  int v = 1;
  pthread_t id;
  pthread_create(&id, 0, t, &v);
  int l = v;
  pthread_join(id, 0);
  return 0;
}
