/* --slice-assumes dropped the memory model's constraints on what t2 reads,
 * and --partial-order reported this assertion as failing. */
#include <pthread.h>
#include <assert.h>
int x;
void *t1(void *a)
{
  x = 1;
  return 0;
}
void *t2(void *a)
{
  assert(x == 0 || x == 1);
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, t1, 0);
  pthread_create(&b, 0, t2, 0);
  return 0;
}
