#include <pthread.h>
int x;
__attribute__((constructor)) static void init(void) { x = 1; }
void *run(void *p) { return 0; }
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, run, 0);
  x = 2;
  pthread_join(t, 0);
}
