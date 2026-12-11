#include <pthread.h>
#include <stdlib.h>

struct pair
{
  int a;
  int b;
};

struct pair *p;

void set(int *x)
{
  *x = 1;
}

void *worker(void *arg)
{
  set(&p->b);
  return NULL;
}

int main()
{
  pthread_t id;
  p = malloc(sizeof(struct pair));
  if (!p)
    return 0;
  pthread_create(&id, NULL, worker, NULL);
  p->a = 2;
  pthread_join(id, NULL);
  return 0;
}
