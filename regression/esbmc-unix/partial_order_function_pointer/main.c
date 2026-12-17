#include <assert.h>
#include <pthread.h>

int x;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;

void add_one(void)
{
  pthread_mutex_lock(&m);
  x = x + 1;
  pthread_mutex_unlock(&m);
}

void add_two(void)
{
  pthread_mutex_lock(&m);
  x = x + 2;
  pthread_mutex_unlock(&m);
}

int nondet_int(void);

void *worker(void *arg)
{
  void (*f)(void) = nondet_int() ? add_one : add_two;
  f();
  return 0;
}

int main(void)
{
  pthread_t t1, t2;
  pthread_create(&t1, 0, worker, 0);
  pthread_create(&t2, 0, worker, 0);
  pthread_join(t1, 0);
  pthread_join(t2, 0);
  assert(x >= 2 && x <= 4);
  return 0;
}
