#include <assert.h>
#include <pthread.h>
#include <stdlib.h>

struct thread
{
  int data;
  pthread_t tid;
};

void *worker(void *arg)
{
  struct thread *t = arg;
  t->data = t->data + 1;
  return NULL;
}

int main()
{
  struct thread *ts[2];
  for (int i = 0; i < 2; i++)
  {
    ts[i] = malloc(sizeof(struct thread));
    if (!ts[i])
      return 0;
    ts[i]->data = 5;
    pthread_create(&ts[i]->tid, NULL, worker, ts[i]);
  }
  for (int i = 0; i < 2; i++)
    pthread_join(ts[i]->tid, NULL);
  assert(ts[0]->data + ts[1]->data == 11);
  return 0;
}
