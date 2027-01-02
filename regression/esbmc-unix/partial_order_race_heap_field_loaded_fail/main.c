#include <pthread.h>
#include <stdlib.h>

struct thread
{
  pthread_t tid;
  int data;
};

void *alloc(size_t size)
{
  void *p = malloc(size);
  if (!p)
    abort();
  return p;
}

void *worker(void *arg)
{
  struct thread *t = arg;
  t->data = 1;
  return NULL;
}

int main()
{
  struct thread **ts = alloc(sizeof(struct thread *));
  ts[0] = alloc(sizeof(struct thread));
  pthread_create(&ts[0]->tid, NULL, worker, ts[0]);
  int d = ts[0]->data;
  pthread_join(ts[0]->tid, NULL);
  return 0;
}
