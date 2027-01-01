#include <pthread.h>

struct task
{
  int pid;
  int data;
} tasks[2];
int out;

void set(int *p)
{
  *p = 1;
}

void *run(void *arg)
{
  struct task *t = arg;
  out = t->data;
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, run, &tasks[1]);
  set(&tasks[0].data);
  pthread_join(id, 0);
  return 0;
}
