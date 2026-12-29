/* #10990: the join orders main's read after the thread's write. */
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
  pthread_join(id, 0);
  int l = v;
  return 0;
}
