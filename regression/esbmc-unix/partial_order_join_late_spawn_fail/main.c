#include <pthread.h>
#include <assert.h>
int x;
pthread_t id;
void *t2(void *a)
{
  x = 1;
  return 0;
}
void *t1(void *a)
{
  pthread_create(&id, 0, t2, 0);
  return 0;
}
int main(void)
{
  pthread_t b;
  pthread_create(&b, 0, t1, 0);
  pthread_join(b, 0);
  pthread_join(id, 0);
  assert(x == 0);
  return 0;
}
