/* #10990: main passes its __thread object's address to a thread, which writes
 * through it. */
#include <pthread.h>
#include <assert.h>
__thread int data;
void *t(void *arg)
{
  data = 7;
  *(int *)arg = 2;
  return 0;
}
int main()
{
  pthread_t a;
  pthread_create(&a, 0, t, &data);
  pthread_join(a, 0);
  assert(data == 2);
  return 0;
}
