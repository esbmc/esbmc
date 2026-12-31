#define _GNU_SOURCE
#include <assert.h>
#include <sys/mman.h>
#include <unistd.h>
int main(void)
{
  mmap(0, 4, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  int i = 0;
  while (i < 3)
  {
    if (i == 7)
      fork();
    i++;
  }
  assert(i == 3);
}
