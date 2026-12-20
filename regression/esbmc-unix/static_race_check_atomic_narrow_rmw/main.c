#include <pthread.h>
_Atomic char c;
void *t(void *a)
{
  c += 1;
  return 0;
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  c += 2;
  return 0;
}
