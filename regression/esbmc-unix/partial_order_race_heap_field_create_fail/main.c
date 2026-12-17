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
  struct thread *t = malloc(sizeof(struct thread));
  if (!t)
    return 0;
  pthread_create(&t->tid, NULL, worker, t);
  int d = t->data;
  pthread_join(t->tid, NULL);
  return 0;
}
