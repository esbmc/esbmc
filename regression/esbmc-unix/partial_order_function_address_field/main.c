#include <assert.h>
#include <pthread.h>

int ext_read(int);

int x;

void add_one(void)
{
  x = x + 1;
}

struct ops
{
  int (*read)(int);
  void (*update)(void);
} ops = {ext_read, add_one};

void *worker(void *arg)
{
  int (*read)(int) = ext_read;
  ops.read(0);
  if (read == ops.read)
    ops.update();
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  pthread_join(t, 0);
  assert(x == 1);
  return 0;
}
