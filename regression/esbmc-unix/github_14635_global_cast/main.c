#include <pthread.h>

struct s
{
  int plain;
  _Atomic int field;
};

struct s object;

void *writer(void *arg)
{
  ((struct s *)arg)->field = 1;
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, writer, &object);
  int x = object.field;
  pthread_join(t, 0);
  return 0;
}
