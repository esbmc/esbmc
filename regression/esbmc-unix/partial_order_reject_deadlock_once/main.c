#include <pthread.h>
pthread_once_t once = PTHREAD_ONCE_INIT;
int g;
void init(void) { g = g + 1; }
void *t(void *a)
{
  pthread_once(&once, init);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_once(&once, init);
  return 0;
}
