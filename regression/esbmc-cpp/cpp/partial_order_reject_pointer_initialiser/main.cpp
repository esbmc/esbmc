#include <pthread.h>
#include <cstdlib>
int *make() { return (int *)malloc(1); }
int *p = make();
int x = *p;
void *t(void *) { return 0; }
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return x;
}
