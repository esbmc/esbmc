#define _GNU_SOURCE
#include <assert.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
int main(void)
{
  pthread_barrier_t *barrier = mmap(
    0,
    sizeof(*barrier),
    PROT_READ | PROT_WRITE,
    MAP_SHARED | MAP_ANONYMOUS,
    -1,
    0);
  if (barrier == MAP_FAILED)
    return 0;
  pthread_barrierattr_t attr;
  pthread_barrierattr_init(&attr);
  pthread_barrierattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
  pthread_barrier_init(barrier, &attr, 2);
  if (fork() == -1)
    return 0;
  pthread_barrier_wait(barrier);
  assert(0);
}
