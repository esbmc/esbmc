/* github #11322: the assertion follows a join that never returns, so it is
   never reached. */
#include <pthread.h>
#include <assert.h>
pthread_t main_id;
void *t(void *a)
{
  pthread_join(main_id, 0);
  assert(0);
  return 0;
}
int main(void)
{
  pthread_t a;
  main_id = pthread_self();
  pthread_create(&a, 0, t, 0);
  pthread_join(a, 0);
  return 0;
}
