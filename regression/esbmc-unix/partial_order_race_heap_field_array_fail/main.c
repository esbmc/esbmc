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
  t->data = 1;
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
    pthread_create(&ts[i]->tid, NULL, worker, ts[i]);
  }
  ts[1]->data = 0;
  for (int i = 0; i < 2; i++)
    pthread_join(ts[i]->tid, NULL);
  return 0;
}
