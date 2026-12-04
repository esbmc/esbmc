/* --rounds 2 misses this lost update; the inferred bound must not. */
#include <pthread.h>
#include <assert.h>
int x = 0;
void *t(void *a)
{
  int r = x;
  x = r + 1;
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
