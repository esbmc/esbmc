#include <pthread.h>
int x;

void check(int cond)
{
  (void)cond;
}

void *writer(void *arg)
{
  x = 1;
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, writer, 0);
  pthread_join(t, 0);
  check(x);
  return 0;
}
