#include <pthread.h>

int *slots[2];

void publish(int **slot, int *p)
{
  *slot = p;
}

void *writer(void *arg)
{
  *slots[1] = 2;
  return 0;
}

int main()
{
  int x = 1;
  publish(&slots[1], &x);
  pthread_t t;
  pthread_create(&t, 0, writer, 0);
  pthread_join(t, 0);
  int y = x;
  return y;
}
