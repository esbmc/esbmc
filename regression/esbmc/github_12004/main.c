#include <pthread.h>
#include <assert.h>
int x;
void *t(void *a)
{
  x = 5;
  return 0;
}
int main()
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  for (int i = 0; i < 2; i++)
    assert(x != 5);
  return 0;
}
