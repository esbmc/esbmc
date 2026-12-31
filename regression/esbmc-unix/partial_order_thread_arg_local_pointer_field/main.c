#include <pthread.h>
#include <assert.h>

typedef struct
{
  pthread_mutex_t m;
  int count;
} counter_t;

typedef struct
{
  counter_t *c;
  int id;
} arg_t;

void *worker(void *p)
{
  arg_t *a = p;
  pthread_mutex_lock(&a->c->m);
  a->c->count++;
  pthread_mutex_unlock(&a->c->m);
  return 0;
}

int main()
{
  counter_t c;
  c.count = 0;
  pthread_mutex_init(&c.m, 0);
  arg_t args[2];
  pthread_t t[2];
  for (int i = 0; i < 2; i++)
  {
    args[i].c = &c;
    args[i].id = i;
    pthread_create(&t[i], 0, worker, &args[i]);
  }
  for (int i = 0; i < 2; i++)
    pthread_join(t[i], 0);
  assert(c.count == 2);
  return 0;
}
