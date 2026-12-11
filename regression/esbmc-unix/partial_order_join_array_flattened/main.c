#include <assert.h>
#include <pthread.h>
#include <stdlib.h>

struct thread
{
  pthread_t tid;
  int data;
};

void *worker(void *arg)
{
  struct thread *t = arg;
  t->data = 1;
  return NULL;
}

int main()
{
  struct thread *ts[1];
  ts[0] = malloc(sizeof(struct thread));
  if (!ts[0])
    return 0;
  ts[0]->data = 0;
  pthread_create(&ts[0]->tid, NULL, worker, ts[0]);
  pthread_join(ts[0]->tid, NULL);
  assert(ts[0]->data == 1);
  return 0;
}
