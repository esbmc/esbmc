/* #10990: main writes g before the join, so the two writes race. */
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
  g = 2;
  pthread_join(t, 0);
  return 0;
}
