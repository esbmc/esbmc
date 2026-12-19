/* #10990: a thread reads a local of a function that ends in a return, which
 * has no DEAD instruction for it, after that function has returned. */
#include <pthread.h>
pthread_t id;
void *t(void *arg)
{
  int x = *(int *)arg;
  return 0;
}
int run(void)
{
  int v = 1;
  pthread_create(&id, 0, t, &v);
  return 0;
}
int main()
{
  run();
  pthread_join(id, 0);
  return 0;
}
