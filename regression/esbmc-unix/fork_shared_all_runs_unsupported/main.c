#define _GNU_SOURCE
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
int g;
void *set(void *arg)
{
  g = 1;
  return 0;
}
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, set, 0);
  if (g == 1)
  {
    mmap(0, 4, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    fork();
  }
}
