#define _GNU_SOURCE
#include <assert.h>
#include <sys/mman.h>
#include <unistd.h>
int nondet_int(void);
int main(void)
{
  mmap(0, 4, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  int x = nondet_int();
  assert(x != 7);
  fork();
}
