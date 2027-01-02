#include <pthread.h>
int n = 4;
void *t(void *a)
{
  char buffer[n];
  buffer[0] = 0;
  return 0;
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_join(a, 0);
  return 0;
}
