#include <pthread.h>

struct task
{
  pthread_t pid;
  int data;
} tasks[1];

void *run(void *arg)
{
  struct task *t = arg;
  int d = t->data;
  return 0;
}

int main(void)
{
  pthread_create(&tasks[0].pid, 0, run, &tasks[0]);
  tasks[0].data = 2;
  pthread_join(tasks[0].pid, 0);
  return 0;
}
