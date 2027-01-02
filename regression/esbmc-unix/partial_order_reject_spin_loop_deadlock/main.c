#include <pthread.h>
int ready;
void *producer(void *a)
{
  ready = 1;
  return 0;
}
int main()
{
  pthread_t t;
  pthread_create(&t, 0, producer, 0);
  while (ready == 0)
    ;
  return 0;
}
