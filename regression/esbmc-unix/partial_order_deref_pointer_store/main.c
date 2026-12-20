#include <assert.h>
#include <pthread.h>

int *slots[2];

void publish(int **slot, int *p)
{
  *slot = p;
}

void *reader(void *arg)
{
  int *p = slots[1];
  if (p)
    *p = 2;
  return 0;
}

int main()
{
  int x = 1;
  publish(&slots[1], &x);
  pthread_t t;
  pthread_create(&t, 0, reader, 0);
  pthread_join(t, 0);
  assert(x == 2);
  return 0;
}
