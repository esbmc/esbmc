/* #10990: pthread_self returns the id pthread_create gave the thread. */
#include <pthread.h>
#include <assert.h>
pthread_t main_id, seen;
void *t(void *arg)
{
  seen = pthread_self();
  return 0;
}
int main()
{
  pthread_t id;
  main_id = pthread_self();
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  assert(pthread_equal(seen, id));
  assert(!pthread_equal(seen, main_id));
  return 0;
}
