#include <assert.h>
#include <pthread.h>

int x;

void add_one(void)
{
  x = x + 1;
}

void add_two(void)
{
  x = x + 2;
}

void (*handler)(void) = add_one;

void *worker(void *arg)
{
  handler = add_two;
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  handler();
  pthread_join(t, 0);
  handler();
  assert(x == 3 || x == 4);
  return 0;
}
