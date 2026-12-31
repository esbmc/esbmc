/* #10990: a thread reads a local of a function that ends in a return, which
 * joins the thread before it returns. */
#include <pthread.h>
#include <assert.h>
pthread_t id;
void *t(void *arg)
{
  int x = *(int *)arg;
  assert(x == 1);
  return 0;
}
int run(void)
{
  int v = 1;
  pthread_create(&id, 0, t, &v);
  pthread_join(id, 0);
  return 0;
}
int main()
{
  run();
  return 0;
}
