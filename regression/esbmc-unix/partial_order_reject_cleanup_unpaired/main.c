#include <pthread.h>

int x;

void set(void *arg)
{
  x = 1;
}

void *pusher(void *arg)
{
  pthread_cleanup_push(set, 0);
  return 0;
}

void *popper(void *arg)
{
  pthread_cleanup_pop(1);
  return 0;
}

int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, pusher, 0);
  pthread_create(&b, 0, popper, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  return 0;
}
