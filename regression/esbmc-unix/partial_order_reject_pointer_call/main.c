#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int *p;
int *make(void)
{
  int *a = malloc(sizeof(int));
  *a = 1;
  return a;
}
void *t(void *arg) { return 0; }
int main(void)
{
  pthread_t id;
  p = make();
  pthread_create(&id, 0, t, 0);
  assert(*p == 1);
  pthread_join(id, 0);
  return 0;
}
