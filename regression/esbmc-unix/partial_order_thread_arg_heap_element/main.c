/* #10990: each thread gets the address of its own element of a heap array. */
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
  for (int i = 0; i < 2; i++)
    pthread_join(id[i], 0);
  assert(a[0] == 1 && a[1] == 1);
  return 0;
}
