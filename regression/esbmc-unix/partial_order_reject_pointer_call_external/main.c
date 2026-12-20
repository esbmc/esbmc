#include <pthread.h>
int *ext(void);
int *p;
void *t(void *arg)
{
  p = ext();
  return 0;
}
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return 0;
}
