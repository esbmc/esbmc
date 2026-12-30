#include <assert.h>
#include <pthread.h>
int main(void)
{
  pthread_attr_t a;
  int state = PTHREAD_CREATE_JOINABLE;
  pthread_attr_init(&a);
  pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
  pthread_attr_getdetachstate(&a, &state);
  assert(state == PTHREAD_CREATE_JOINABLE);
}
