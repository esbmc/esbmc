#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int g;
int main()
{
  pthread_mutex_lock(&m);
  g++;
  pthread_mutex_unlock(&m);
  __ESBMC_assert(g == 1, "g");
  return 0;
}
