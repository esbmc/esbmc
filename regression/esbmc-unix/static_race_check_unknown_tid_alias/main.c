#include <pthread.h>
int x;
void *t(void *a) { x = 1; return 0; }
void *self(void *a) { return (void *)pthread_self(); }
int main(void) { pthread_t a, b; pthread_create(&a, 0, t, 0); pthread_create(&b, 0, self, 0);
  pthread_join(b, (void **)&a); pthread_join(a, 0); x = 2; return 0; }
