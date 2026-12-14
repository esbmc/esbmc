#include <pthread.h>
#include <time.h>
pthread_cond_t c = PTHREAD_COND_INITIALIZER;
struct timespec ts;
int main()
{
  pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_timedwait(&c, &m, &ts);
  return 0;
}
