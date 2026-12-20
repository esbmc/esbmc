/* #10990: the thread may write main's local after its block ends. */
#include <pthread.h>
void *t(void *arg)
{
  *(int *)arg = 1;
  return 0;
}
int main()
{
  pthread_t id;
  {
    int v = 0;
    pthread_create(&id, 0, t, &v);
  }
  pthread_join(id, 0);
  return 0;
}
