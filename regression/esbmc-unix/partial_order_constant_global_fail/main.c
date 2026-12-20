/* #10990: n is never written after its initialiser, so it is not an event
   and symex unwinds the loops it bounds without --unwind. The threads
   update count without the lock, so one update may be lost. */
#include <pthread.h>
#include <assert.h>
int n = 2;
int count;
void *t(void *a)
{
  int s = 0;
  for (int k = 0; k < n; k++)
    s++;
  int c = count;
  count = c + s;
  return 0;
}
int main()
{
  pthread_t id[2];
  for (int i = 0; i < n; i++)
    pthread_create(&id[i], 0, t, 0);
  for (int i = 0; i < n; i++)
    pthread_join(id[i], 0);
  assert(count == n * n);
  return 0;
}
