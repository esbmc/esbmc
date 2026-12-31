/* Symex reads the mutex kind through pthread_mutex_initializer, which no
 * function called here refers to, so it must be linked all the same. */
#include <assert.h>
#include <pthread.h>

int main(void)
{
  pthread_mutexattr_t attr;
  pthread_mutex_t mutex;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&mutex, &attr);

  assert(pthread_mutex_trylock(&mutex) == 0);
  assert(pthread_mutex_trylock(&mutex) == 0);
  return 0;
}
