#include <pthread.h>
#include <assert.h>
pthread_once_t once = PTHREAD_ONCE_INIT;
int count;
void init(void) { count = count + 1; }
void *t(void *a)
{
  pthread_once(&once, init);
  assert(count == 1);
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(count == 1);
  return 0;
}
