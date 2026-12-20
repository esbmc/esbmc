/* #10990: the join orders main's write of g after the thread's. */
#include <pthread.h>
int g;
void *writer(void *arg)
{
  g = 1;
  return 0;
}
int main()
{
  pthread_t t;
  pthread_create(&t, 0, writer, 0);
  pthread_join(t, 0);
  g = 2;
  return 0;
}
