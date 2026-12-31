#define _GNU_SOURCE
#include <assert.h>
#include <sys/mman.h>
#include <unistd.h>
int nondet_int(void);
int main(void)
{
  int c = nondet_int();
  int n = nondet_int();
  mmap(0, 4, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (c == 4)
    fork();
  int i = 0;
  while (i < n)
    i++;
  assert(i != 3);
}
