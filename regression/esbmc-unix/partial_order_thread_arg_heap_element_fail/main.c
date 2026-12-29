/* #10990: main may read the second element before its thread writes it. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
void *t(void *arg)
{
  *(int *)arg += 1;
  return 0;
}
int main(void)
{
  pthread_t id[2];
  int *a = calloc(2, sizeof(int));
  if (!a)
    return 0;
  for (int i = 0; i < 2; i++)
    pthread_create(&id[i], 0, t, &a[i]);
  pthread_join(id[0], 0);
  assert(a[0] == 1 && a[1] == 1);
  return 0;
}
