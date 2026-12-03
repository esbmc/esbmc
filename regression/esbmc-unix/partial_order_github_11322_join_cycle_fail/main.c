/* github #11322: the assertion fails before either join. main and t join each
   other, so neither join returns. */
#include <pthread.h>
#include <assert.h>
pthread_t main_id;
void *t(void *a)
{
  assert(0);
  pthread_join(main_id, 0);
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
