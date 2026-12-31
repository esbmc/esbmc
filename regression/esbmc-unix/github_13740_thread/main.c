#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>

void *worker(void *arg)
{
  fopen("/no/such/file", "r");
  errno = EINVAL;
  return NULL;
}

int main(void)
{
  pthread_t thread;
  errno = 0;
  pthread_create(&thread, NULL, worker, NULL);
  int before = errno;
  pthread_join(thread, NULL);
  assert(before == 0 && errno == 0); /* C11 7.5p2: errno is thread-local */
  return 0;
}
