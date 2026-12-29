/* #10990: with --deadlock-check, a wait that no signal ends is a deadlock, but
   --partial-order lets every wait wake at will. */
#include <pthread.h>
#include <time.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
pthread_cond_t c = PTHREAD_COND_INITIALIZER;
struct timespec ts;
int main()
{
  pthread_mutex_lock(&m);
  pthread_cond_timedwait(&c, &m, &ts);
  pthread_mutex_unlock(&m);
  return 0;
}
