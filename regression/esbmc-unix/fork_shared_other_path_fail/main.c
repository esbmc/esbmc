#define _GNU_SOURCE
#include <assert.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
int nondet_int(void);
int g;
void *work(void *arg)
{
  g = 1;
  g = 0;
  return 0;
}
int main(void)
{
  pthread_t t;
  int c = nondet_int();
  mmap(0, 4, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  pthread_create(&t, 0, work, 0);
  if (c == 4)
    fork();
  pthread_join(t, 0);
  assert(c != 5);
}
