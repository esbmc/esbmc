/* #10990: main stores its __thread object's address in a global pointer, and a
 * thread writes through it; the thread's own instance is another object. */
#include <pthread.h>
#include <assert.h>
__thread int data;
int *p;
void *t(void *arg)
{
  data = 7;
  *p = 2;
  return 0;
}
int main()
{
  p = &data;
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_join(a, 0);
  assert(data == 2);
  return 0;
}
