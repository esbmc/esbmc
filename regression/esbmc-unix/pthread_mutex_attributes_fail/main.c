#include <assert.h>
#include <pthread.h>
int main(void)
{
  pthread_mutexattr_t a;
  int i = PTHREAD_PROCESS_PRIVATE;
  pthread_mutexattr_init(&a);
  pthread_mutexattr_setpshared(&a, PTHREAD_PROCESS_SHARED);
  pthread_mutexattr_getpshared(&a, &i);
  assert(i == PTHREAD_PROCESS_PRIVATE);
}
