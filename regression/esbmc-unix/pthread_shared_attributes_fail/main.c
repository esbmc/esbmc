#include <assert.h>
#include <pthread.h>
int main(void)
{
  pthread_barrierattr_t b;
  int i;
  pthread_barrierattr_init(&b);
  pthread_barrierattr_setpshared(&b, PTHREAD_PROCESS_SHARED);
  pthread_barrierattr_getpshared(&b, &i);
  assert(i == PTHREAD_PROCESS_PRIVATE);
}
