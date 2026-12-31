#include <assert.h>
#include <pthread.h>

int done1, done2;

void set(void *flag)
{
  *(int *)flag = 1;
}

void *t1(void *arg)
{
  pthread_cleanup_push(set, &done1);
  pthread_cleanup_pop(1);
  return 0;
}

void *t2(void *arg)
{
  pthread_cleanup_push(set, &done2);
  pthread_cleanup_pop(1);
  return 0;
}

int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, t1, 0);
  pthread_create(&b, 0, t2, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(done1 && done2);
  return 0;
}
