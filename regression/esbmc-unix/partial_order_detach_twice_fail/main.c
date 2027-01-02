/* #10990: detaching a thread twice is undefined, whichever thread runs first. */
#include <pthread.h>
pthread_t id1, id2;
void *t1(void *arg)
{
  pthread_detach(pthread_self());
  return 0;
}
void *t2(void *arg)
{
  pthread_detach(id1);
  return 0;
}
int main()
{
  pthread_create(&id1, 0, t1, 0);
  pthread_create(&id2, 0, t2, 0);
  return 0;
}
