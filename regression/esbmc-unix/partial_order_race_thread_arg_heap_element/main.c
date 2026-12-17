/* #10990: threads that write distinct elements of a heap array do not race. */
#include <pthread.h>
#include <stdlib.h>
void *t(void *arg)
{
  *(int *)arg = 1;
  return 0;
}
int main(void)
{
  pthread_t id[2];
  int *a = malloc(2 * sizeof(int));
  if (!a)
    return 0;
  for (int i = 0; i < 2; i++)
    pthread_create(&id[i], 0, t, &a[i]);
  for (int i = 0; i < 2; i++)
    pthread_join(id[i], 0);
  return 0;
}
