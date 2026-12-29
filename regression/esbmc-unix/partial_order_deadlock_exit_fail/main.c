/* With --deadlock-check, main's exit() does not hide t's assertion, which a
   run reaches before main exits. */
#include <pthread.h>
#include <assert.h>
#include <stdlib.h>
void *t(void *a)
{
  assert(0);
  return 0;
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  exit(0);
}
