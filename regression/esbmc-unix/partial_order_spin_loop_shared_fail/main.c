/* Each iteration writes the shared counter, so none is dropped, and main can
 * see the count the second iteration leaves. */
#include <pthread.h>
#include <assert.h>
int ready, count;
void *t(void *a)
{
  while (ready == 0)
    count = count + 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  assert(count < 2);
  return 0;
}
