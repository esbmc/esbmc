#define _GNU_SOURCE
#include <assert.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
int main(void)
{
  int *p = mmap(
    0, sizeof(*p), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED)
    return 0;
  pid_t child = fork();
  if (child == -1)
    return 0;
  if (child == 0)
  {
    *p = 1;
    _exit(0);
  }
  wait(0);
  assert(*p == 0);
}
