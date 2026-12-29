#include <pthread.h>
#include <assert.h>
int x;
void *t1(void *arg)
{
  x = 1;
  return (void *)(long)(x + 41);
}
int main()
{
  pthread_t t;
  void *r = 0;
  pthread_create(&t, 0, t1, 0);
  pthread_join(t, &r);
  assert((long)r != 42);
  return 0;
}
