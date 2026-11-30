/* #10990: under --partial-order --program-only a trylock is a LOCK event,
   when it takes its mutex, and a BUSY event, when it finds it held. */
#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int main()
{
  if (pthread_mutex_trylock(&m) == 0)
    pthread_mutex_unlock(&m);
  return 0;
}
