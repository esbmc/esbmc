#include <assert.h>
#include <pthread.h>
#include <string.h>

/* Each intrinsic reads done before main writes 7, which symex runs first. */
int done;

void *worker(void *arg)
{
  int x, y;
  memcpy(&x, &done, sizeof(int));
  assert(x != 7);
  memmove(&y, &done, sizeof(int));
  assert(y != 7);
  int seven = 7;
  assert(memcmp(&seven, &done, sizeof(int)) != 0);
  assert(memchr(&done, 7, sizeof(int)) == 0);
  return 0;
}

int main()
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  pthread_join(t, 0);
  done = 7;
  return 0;
}
