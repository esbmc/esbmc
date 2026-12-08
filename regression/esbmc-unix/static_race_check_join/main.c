#include <pthread.h>
#include <assert.h>
int x;
void *t(void *a) { x = 1; return 0; }
int main(void) { pthread_t a; x = 3; pthread_create(&a, 0, t, 0); pthread_join(a, 0); assert(x == 1); return 0; }
