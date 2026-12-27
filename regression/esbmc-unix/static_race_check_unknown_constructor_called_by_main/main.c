#include <pthread.h>
int g;
void *worker(void *arg)
{
  g++;
  return 0;
}
/* Runs before main as well, so two workers race. */
__attribute__((constructor)) void start(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
}
int main(void)
{
  start();
  return 0;
}
